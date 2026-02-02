from pydantic import BaseModel, Field
from typing import Literal

class ExperimentConfig(BaseModel):
    name: str
    output_dir: str

class ModelConfig(BaseModel):
    name: str
    pretrained: bool

class DatasetConfig(BaseModel):
    type: Literal["imagefolder"]
    train_dir: str
    val_dir: str
    num_classes: int = Field(gt=1)
    image_size: int = Field(gt=0)

class TrainingConfig(BaseModel):
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    learning_rate: float = Field(gt=0)

class SystemConfig(BaseModel):
    device: Literal["cpu", "cuda"]
    seed: int

class Config(BaseModel):
    experiment: ExperimentConfig
    model: ModelConfig
    dataset: DatasetConfig
    training: TrainingConfig
    system: SystemConfig