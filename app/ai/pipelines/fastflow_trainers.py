import copy
import gc
import json
import os
import time
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from app.ai.models.fastflow import FastflowModel
from app.ai.models.loss import FastflowLoss
from app.ai.pipelines.utils.model_cache import ModelCache
from app.core.constants import DEFAULT_FAST_FLOW_CONFIGS
from app.core.enums import Screen
from app.core.loggers import get_app_logger

logger = get_app_logger()


class FastFlowTrainer:

    def __init__(self,
                 input_size: int = 224,
                 backbone: str = 'resnet18',
                 flow_steps: int = 8,
                 conv3x3_only: bool = False,
                 hidden_ratio: float = 1.0,
                 lr: float = 1e-3,
                 weight_decay: float = 1e-5,
                 log_dir: Optional[str] = None,
                 client=None):

        self.client = client
        self.input_size = input_size
        self.backbone = backbone
        self.flow_steps = flow_steps
        self.conv3x3_only = conv3x3_only
        self.hidden_ratio = hidden_ratio
        self.lr = lr
        self.weight_decay = weight_decay

        self.model = FastflowModel(
            input_size=(self.input_size, self.input_size),
            backbone=self.backbone,
            pre_trained=True,
            flow_steps=self.flow_steps,
            conv3x3_only=self.conv3x3_only,
            hidden_ratio=self.hidden_ratio,
        )
        self.loss = FastflowLoss()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device=self.device)
        params_to_update = []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                params_to_update.append(param)

        self.optimizer = torch.optim.AdamW(
            params_to_update, lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=200)

        self.writer = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir)

    def _losses(self, batch: torch.Tensor):
        hidden_variables, jacobians = self.model(batch)
        loss = self.loss(hidden_variables, jacobians)
        return loss, hidden_variables, jacobians

    def train_epoch(self, data_loader: DataLoader, epoch: int, epochs: int):
        self.model.train()
        train_loss = 0
        train_count = 0
        training_data = {
            "status_process": f"Epoch {epoch}/{epochs}: Đang xử lý...",
            "weight_path": None
        }
        with tqdm(data_loader, desc=f"[Epoch:{epoch}][Train]", unit="batch") as pbar:
            for batch_idx, batch in enumerate(pbar):
                try:
                    batch = batch.to(self.device, dtype=torch.float32)
                    self.optimizer.zero_grad()
                    loss, hidden_variables, jacobians = self._losses(batch)
                    loss.backward()
                    self.optimizer.step()
                    train_loss += loss.item()
                    train_count += 1
                    pbar.set_postfix(loss=loss.item())
                    # print("Result ... ==================")
                    if self.client:
                        self.client.send(
                            screen=Screen.SCREEN_C_2,
                            status_code="D014",
                            data=training_data
                        )
                    del loss, hidden_variables, jacobians, batch
                    if torch.cuda.is_available() and batch_idx % 10 == 0:
                        torch.cuda.empty_cache()
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        logger.error(f"OOM error at batch {batch_idx}. Clearing cache and continuing...")
                        # Try to recover from OOM
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    else:
                        raise e
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return train_loss / train_count

    def fit(self,
            data_loader: DataLoader,
            epochs: int = 20):
        try:
            for epoch in range(1, epochs + 1):
                train_loss = self.train_epoch(data_loader, epoch, epochs)
                self.scheduler.step()
                torch.cuda.empty_cache()
                gc.collect()

                if self.writer:
                    self.writer.add_scalar("LR", self.optimizer.param_groups[0]["lr"], epoch)
                    self.writer.add_scalar('loss/train', train_loss, epoch)

                logger.info(f"Epoch {epoch}/{epochs} - Loss: {train_loss:.6f}")

        except Exception as e:
            logger.error(f"Training interrupted: {e}")
            raise

        finally:
            # ALWAYS close writer, even if error occurs
            if self.writer:
                try:
                    self.writer.close()
                    self.writer = None
                except Exception as e:
                    logger.warning(f"Error closing writer: {e}")

            # Final GPU cleanup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def save_model(self, weight_path: str, global_size: Tuple[int, int]):
        parent_dir = Path(weight_path).parent.absolute()
        os.makedirs(parent_dir, exist_ok=True)

        model_config = copy.deepcopy(DEFAULT_FAST_FLOW_CONFIGS)
        model_config['input_size'] = self.input_size
        model_config['flow_steps'] = self.flow_steps
        model_config['conv3x3_only'] = self.conv3x3_only
        model_config['hidden_ratio'] = self.hidden_ratio
        model_config['backbone'] = self.backbone
        model_config['lr'] = self.lr
        model_config['weight_decay'] = self.weight_decay

        check_points = {
            'global_size': {
                'height': global_size[0],
                'width': global_size[1],
            },
            'model_config': json.dumps(model_config),
            'model_state_dict': self.model.state_dict(),
        }
        torch.save(check_points, weight_path)
        logger.info(weight_path)

    @staticmethod
    def load_model_weight(weight_path: str, use_cache: bool = True):
        """
        Load model với optional caching
        Production: use_cache=True (default)
        Development: use_cache=False để force reload
        """
        # Check cache first
        if use_cache:
            cache = ModelCache()
            cached_data = cache.get(weight_path)
            if cached_data is not None:
                return cached_data

        # Cache miss - load from disk
        logger.info(f"📁 Loading model from disk: {weight_path}")
        start_time = time.perf_counter()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(weight_path, map_location=device)
        model_config = json.loads(checkpoint['model_config'])

        model = FastFlowTrainer.create_model_from_config(model_config)
        model.load_state_dict(checkpoint['model_state_dict'])

        global_size = checkpoint['global_size']
        height, width = global_size['height'], global_size['width']

        result = (model, (height, width))

        load_time = time.perf_counter() - start_time
        logger.info(f"✅ Model loaded in {load_time:.2f}s")

        # Cache for future use
        if use_cache:
            cache.put(weight_path, result)

        return result

    @staticmethod
    def preload_models(weight_paths: List[str]):
        """
        Preload multiple models into cache
        Call this during application startup
        """
        logger.info(f"🚀 Preloading {len(weight_paths)} models...")

        for weight_path in weight_paths:
            try:
                FastFlowTrainer.load_model_weight(weight_path, use_cache=True)
                logger.info(f"  ✅ Preloaded: {weight_path}")
            except Exception as e:
                logger.error(f"  ❌ Failed to preload {weight_path}: {e}")

        cache = ModelCache()
        stats = cache.get_stats()
        logger.info(f"📊 Preload complete. Cache stats: {stats}")

    @staticmethod
    def create_model_from_config(model_config: dict):
        input_size = model_config['input_size']
        backbone = model_config['backbone']
        flow_steps = model_config['flow_steps']
        conv3x3_only = model_config['conv3x3_only']
        hidden_ratio = model_config['hidden_ratio']
        model = FastflowModel(
            input_size=(input_size, input_size),
            backbone=backbone,
            pre_trained=True,
            flow_steps=flow_steps,
            conv3x3_only=conv3x3_only,
            hidden_ratio=hidden_ratio,
        )
        return model

    @classmethod
    def load_trainer(cls, model_config: Dict[str, Any]):
        return cls(**model_config)

    def __del__(self):
        """Cleanup when trainer is destroyed."""
        if self.writer is not None:
            try:
                self.writer.close()
            except:
                pass

        # Final GPU cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
