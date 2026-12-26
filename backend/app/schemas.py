from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

# Limits tuned for an 8 GB GPU (SD 1.5, fp16). Override by editing these constants.
MIN_SIDE = 256
MAX_SIDE = 768
# Total pixels per job across the whole batch, e.g. 4 x 512x512 or 2 x 768x512 or 1 x 768x768.
PIXEL_BUDGET = 4 * 512 * 512


class GenParams(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    negative_prompt: str = Field(default="", max_length=1000)
    width: int = 512
    height: int = 512
    steps: int = Field(default=25, ge=1, le=60)
    guidance: float = Field(default=7.5, ge=1.0, le=20.0)
    seed: Optional[int] = Field(default=None, ge=0, le=2**32 - 1)
    num_images: int = Field(default=1, ge=1, le=4)
    # Only used by image-to-image: 0.05 = barely change the input, 1.0 = ignore it.
    strength: float = Field(default=0.7, ge=0.05, le=1.0)

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Prompt must not be empty")
        return v

    @model_validator(mode="after")
    def check_size(self):
        for name in ("width", "height"):
            v = getattr(self, name)
            if v % 8 != 0:
                raise ValueError(f"{name} must be a multiple of 8 (got {v})")
            if not MIN_SIDE <= v <= MAX_SIDE:
                raise ValueError(f"{name} must be between {MIN_SIDE} and {MAX_SIDE} (got {v})")
        per_image = self.width * self.height
        max_images = max(1, PIXEL_BUDGET // per_image)
        if self.num_images > max_images:
            raise ValueError(
                f"{self.num_images} images at {self.width}x{self.height} is more than an 8 GB GPU "
                f"handles safely; use at most {max_images} image(s) at this size"
            )
        return self
