import os
import json
import time
import csv
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from diffusers import (
    StableDiffusionPipeline,
    UNet2DConditionModel,
    AutoencoderKL,
    DDPMScheduler,
)
from transformers import (
    CLIPTextModel,
    CLIPTokenizer,
    CLIPModel,
    CLIPProcessor,
)
from peft import LoraConfig, get_peft_model
from diffusers.optimization import get_scheduler
from tqdm.auto import tqdm

# 1. 基础配置（5070 Laptop 安全参数）
BASE_MODEL_PATH = "models/stable-diffusion-v1-5"
DATASET_PATH = "./dataset/cyberpunk_lora/images"
OUTPUT_DIR = "./experiments/lora_cyberpunk_5070"

PROMPT = (
    "cyberpunk cityscape, futuristic urban night scene, "
    "neon lights, high contrast lighting, dense buildings, "
    "sci-fi atmosphere, ultra detailed, cinematic"
)

TEST_PROMPT = (
    "wide cyberpunk city street at night, glowing neon signs, "
    "rainy pavement, futuristic skyscrapers, cinematic, ultra detailed"
)

NEGATIVE_PROMPT = (
    "people, person, human, face, portrait, cartoon, anime, "
    "illustration, low quality, blurry, text, watermark, logo"
)

RESOLUTION = 512
BATCH_SIZE = 1
LEARNING_RATE = 1e-5
MAX_TRAIN_STEPS = 700
SAVE_EVERY = 200
TEST_EVERY = 100
SEED = 42

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

torch.manual_seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "test_images"), exist_ok=True)


# 2. 数据集
class ImageDataset(Dataset):
    def __init__(self, root, size):
        self.paths = list(Path(root).rglob("*.jpg")) + list(Path(root).rglob("*.png"))
        if len(self.paths) == 0:
            raise ValueError("❌ Dataset folder is empty.")
        self.size = size
        self.prompt = PROMPT

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = img.resize((self.size, self.size), Image.BICUBIC)
        img = torch.tensor(np.array(img)).permute(2, 0, 1).float() / 255
        img = img * 2 - 1
        return {"pixel_values": img, "prompt": self.prompt}


dataset = ImageDataset(DATASET_PATH, RESOLUTION)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# 3. 模型加载
tokenizer = CLIPTokenizer.from_pretrained(BASE_MODEL_PATH, subfolder="tokenizer")

text_encoder = CLIPTextModel.from_pretrained(
    BASE_MODEL_PATH, subfolder="text_encoder", torch_dtype=dtype
).to(device)
text_encoder.requires_grad_(False)

vae = AutoencoderKL.from_pretrained(
    BASE_MODEL_PATH, subfolder="vae", torch_dtype=dtype
).to(device)
vae.requires_grad_(False)

unet = UNet2DConditionModel.from_pretrained(
    BASE_MODEL_PATH, subfolder="unet", torch_dtype=dtype
).to(device)

# 4. LoRA 注入
lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    init_lora_weights="gaussian",
)

unet = get_peft_model(unet, lora_config)
unet.print_trainable_parameters()

optimizer = torch.optim.AdamW(unet.parameters(), lr=LEARNING_RATE)

# 5. Scheduler
noise_scheduler = DDPMScheduler.from_pretrained(
    BASE_MODEL_PATH, subfolder="scheduler"
)

lr_scheduler = get_scheduler(
    "constant", optimizer, num_warmup_steps=0, num_training_steps=MAX_TRAIN_STEPS
)

# 6. CLIP 评估
clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-large-patch14"
).cpu()
clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-large-patch14"
)
clip_model.eval()


@torch.no_grad()
def compute_clip_score(image, text):
    inputs = clip_processor(
        text=[text], images=image, return_tensors="pt", padding=True
    )
    return clip_model(**inputs).logits_per_image.item()

# 7. 测试 Pipeline
test_pipe = StableDiffusionPipeline.from_pretrained(
    BASE_MODEL_PATH,
    vae=vae,
    text_encoder=text_encoder,
    tokenizer=tokenizer,
    unet=unet,
    safety_checker=None,
    feature_extractor=None,
    torch_dtype=dtype,
).to(device)

test_pipe.enable_attention_slicing()

# 8. 日志文件
loss_csv = os.path.join(OUTPUT_DIR, "loss.csv")
clip_csv = os.path.join(OUTPUT_DIR, "clip.csv")

with open(loss_csv, "w", newline="") as f:
    csv.writer(f).writerow(["step", "loss"])

with open(clip_csv, "w", newline="") as f:
    csv.writer(f).writerow(["step", "clip_score"])

# 9. 训练循环（稳）
global_step = 0
start_time = time.time()
unet.train()

for epoch in range(9999):
    for batch in tqdm(dataloader, desc=f"Epoch {epoch}"):

        if global_step >= MAX_TRAIN_STEPS:
            break

        pixel_values = batch["pixel_values"].to(device, dtype=dtype)

        latents = vae.encode(pixel_values).latent_dist.sample()
        latents *= vae.config.scaling_factor

        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0, noise_scheduler.config.num_train_timesteps,
            (latents.shape[0],), device=device
        ).long()

        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

        text_ids = tokenizer(
            batch["prompt"],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            return_tensors="pt"
        ).input_ids.to(device)

        with torch.no_grad():
            text_emb = text_encoder(text_ids)[0]

        pred = unet(noisy_latents, timesteps, text_emb).sample
        loss = torch.nn.functional.mse_loss(pred.float(), noise.float())

        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

        global_step += 1

        with open(loss_csv, "a", newline="") as f:
            csv.writer(f).writerow([global_step, loss.item()])

        # ===== 测试 & CLIP =====
        if global_step % TEST_EVERY == 0:
            torch.cuda.empty_cache()
            unet.eval()
            with torch.no_grad():
                image = test_pipe(
                    TEST_PROMPT,
                    negative_prompt=NEGATIVE_PROMPT,
                    num_inference_steps=30,
                    guidance_scale=7.5,
                    num_images_per_prompt=1,
                ).images[0]

            clip_score = compute_clip_score(image, TEST_PROMPT)

            image.save(
                os.path.join(
                    OUTPUT_DIR, "test_images", f"step_{global_step}.png"
                )
            )

            with open(clip_csv, "a", newline="") as f:
                csv.writer(f).writerow([global_step, clip_score])

            unet.train()

    if global_step >= MAX_TRAIN_STEPS:
        break

# 10. 实验信息保存
train_time_min = (time.time() - start_time) / 60
max_vram = (
    torch.cuda.max_memory_allocated() / 1024 ** 2
    if device == "cuda" else 0
)

experiment_info = {
    "base_model": BASE_MODEL_PATH,
    "dataset": DATASET_PATH,
    "num_images": len(dataset),
    "resolution": RESOLUTION,
    "lora_rank": lora_config.r,
    "learning_rate": LEARNING_RATE,
    "train_steps": MAX_TRAIN_STEPS,
    "train_time_minutes": train_time_min,
    "max_vram_MB": max_vram,
    "seed": SEED,
}

with open(os.path.join(OUTPUT_DIR, "experiment.json"), "w") as f:
    json.dump(experiment_info, f, indent=2)

unet.save_pretrained(os.path.join(OUTPUT_DIR, "lora_final"))

print("✅ Training finished successfully.")
print(f"📊 Results saved to: {OUTPUT_DIR}")
