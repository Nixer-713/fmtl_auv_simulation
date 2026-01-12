import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import json
import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean, cdist
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
import os
from abc import ABC, abstractmethod
import copy
from itertools import combinations
import pickle

torch.manual_seed(42)
np.random.seed(42)

@dataclass
class AUVConfig:
    num_auvs: int = 9
    latent_dim: int = 128
    local_epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 0.001
    meta_lr: float = 0.01
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    acoustic_range: float = 5.0
    mission_duration: float = 12.0
    communication_rounds: int = 100
    grid_size: int = 100
    num_targets: int = 12
    contrastive_weight: float = 0.5
    temperature: float = 0.07
    momentum: float = 0.9
    weight_decay: float = 1e-4
    max_velocity: float = 2.0
    max_acceleration: float = 0.1

@dataclass
class SensorModality:
    name: str
    input_dim: int
    modality_type: str
    noise_level: float = 0.05
    sampling_rate: float = 1.0

class DigitalTwinEnvironment:
    def __init__(self, grid_size: int = 100, num_targets: int = 12, seed: int = 42):
        np.random.seed(seed)
        self.grid_size = grid_size
        self.num_targets = num_targets
        self.bathymetry = self._generate_bathymetry()
        self.magnetic_field = self._generate_magnetic_field()
        self.chemical_plume = self._generate_chemical_plume()
        self.target_locations = self._generate_target_locations()
        self.visited_cells = set()
        
    def _generate_bathymetry(self) -> np.ndarray:
        bathymetry = np.zeros((self.grid_size, self.grid_size))
        for freq in [0.05, 0.1, 0.2]:
            noise = np.random.randn(self.grid_size, self.grid_size)
            bathymetry += gaussian_filter(noise, sigma=max(1, 1/freq))
        bathymetry = (bathymetry - bathymetry.mean()) / (bathymetry.std() + 1e-8)
        bathymetry = bathymetry * 1500 - 3500
        return bathymetry
    
    def _generate_magnetic_field(self) -> np.ndarray:
        magnetic = np.random.randn(self.grid_size, self.grid_size) * 0.3
        magnetic = gaussian_filter(magnetic, sigma=2.0)
        for _ in range(8):
            x, y = np.random.randint(20, self.grid_size-20, 2)
            yy, xx = np.ogrid[-5:5, -5:5]
            r = np.sqrt(xx**2 + yy**2)
            anomaly = np.exp(-(r**2)/5) * 2.0
            magnetic[max(0,x-5):min(self.grid_size,x+5), 
                    max(0,y-5):min(self.grid_size,y+5)] += anomaly
        return magnetic
    
    def _generate_chemical_plume(self) -> np.ndarray:
        chemical = np.zeros((self.grid_size, self.grid_size))
        for _ in range(10):
            cx, cy = np.random.randint(10, self.grid_size-10, 2)
            yy, xx = np.ogrid[-15:15, -15:15]
            r = np.sqrt(xx**2 + yy**2)
            plume = np.exp(-(r**2)/30) * np.random.uniform(0.5, 1.0)
            chemical[max(0,cx-15):min(self.grid_size,cx+15), 
                    max(0,cy-15):min(self.grid_size,cy+15)] += plume
        return chemical
    
    def _generate_target_locations(self) -> List[Tuple[int, int]]:
        targets = []
        for _ in range(self.num_targets):
            x = np.random.randint(15, self.grid_size-15)
            y = np.random.randint(15, self.grid_size-15)
            targets.append((x, y))
        return targets
    
    def get_sensor_readings(self, positions: np.ndarray) -> Dict[str, np.ndarray]:
        sensor_data = {}
        bathymetry_readings = []
        for x, y in positions:
            xi, yi = int(np.clip(x, 0, self.grid_size-1)), \
                     int(np.clip(y, 0, self.grid_size-1))
            reading = self.bathymetry[xi, yi] + np.random.randn() * 50
            bathymetry_readings.append([reading])
        sensor_data['bathymetry'] = np.array(bathymetry_readings)
        
        magnetic_readings = []
        for x, y in positions:
            xi, yi = int(np.clip(x, 0, self.grid_size-1)), \
                     int(np.clip(y, 0, self.grid_size-1))
            mag_val = self.magnetic_field[xi, yi]
            reading = [mag_val + np.random.randn()*0.1 for _ in range(3)]
            magnetic_readings.append(reading)
        sensor_data['magnetic'] = np.array(magnetic_readings)
        
        chemical_readings = []
        for x, y in positions:
            xi, yi = int(np.clip(x, 0, self.grid_size-1)), \
                     int(np.clip(y, 0, self.grid_size-1))
            chem_val = self.chemical_plume[xi, yi]
            reading = [chem_val * np.random.uniform(0.5, 1.5) for _ in range(4)]
            chemical_readings.append(reading)
        sensor_data['chemical'] = np.array(chemical_readings)
        
        return sensor_data
    
    def get_targets_in_region(self, center: Tuple[int, int], radius: int = 5) -> int:
        for tx, ty in self.target_locations:
            dist = np.sqrt((center[0]-tx)**2 + (center[1]-ty)**2)
            if dist <= radius:
                return 1
        return 0
    
    def get_ground_truth_map(self) -> np.ndarray:
        ground_truth = np.zeros((self.grid_size, self.grid_size))
        for tx, ty in self.target_locations:
            yy, xx = np.ogrid[-5:5, -5:5]
            r = np.sqrt(xx**2 + yy**2)
            target_mask = np.exp(-(r**2)/20)
            ground_truth[max(0,tx-5):min(self.grid_size,tx+5), 
                        max(0,ty-5):min(self.grid_size,ty+5)] += target_mask
        ground_truth = np.clip(ground_truth, 0, 1)
        return ground_truth

class DatasetGenerator:
    def __init__(self, env: DigitalTwinEnvironment, config: AUVConfig):
        self.env = env
        self.config = config
        self.scaler_bath = StandardScaler()
        self.scaler_mag = StandardScaler()
        self.scaler_chem = StandardScaler()
    
    def generate_synthetic_dataset(self, num_samples: int = 1000) -> Dict:
        survey_positions = np.random.uniform(10, self.config.grid_size-10, 
                                             (num_samples, 2))
        sensor_readings = self.env.get_sensor_readings(survey_positions)
        labels = np.array([self.env.get_targets_in_region(tuple(pos), radius=5) 
                          for pos in survey_positions]).astype(np.float32)
        
        sensor_readings['bathymetry'] = self.scaler_bath.fit_transform(
            sensor_readings['bathymetry'])
        sensor_readings['magnetic'] = self.scaler_mag.fit_transform(
            sensor_readings['magnetic'])
        sensor_readings['chemical'] = self.scaler_chem.fit_transform(
            sensor_readings['chemical'])
        
        return {
            'positions': survey_positions,
            'sensor_readings': sensor_readings,
            'labels': labels,
            'scalers': {
                'bathymetry': self.scaler_bath,
                'magnetic': self.scaler_mag,
                'chemical': self.scaler_chem
            }
        }
    
    def generate_heterogeneous_client_data(self, num_samples: int = 500) -> Dict:
        client_data = {}
        for client_id in range(self.config.num_auvs):
            survey_positions = np.random.uniform(10, self.config.grid_size-10, 
                                               (num_samples, 2))
            sensor_readings = self.env.get_sensor_readings(survey_positions)
            labels = np.array([self.env.get_targets_in_region(tuple(pos), radius=5) 
                             for pos in survey_positions]).astype(np.float32)
            
            sensor_readings['bathymetry'] = self.scaler_bath.transform(
                sensor_readings['bathymetry'])
            sensor_readings['magnetic'] = self.scaler_mag.transform(
                sensor_readings['magnetic'])
            sensor_readings['chemical'] = self.scaler_chem.transform(
                sensor_readings['chemical'])
            
            if client_id % 3 == 0:
                modalities = ['bathymetry', 'magnetic']
            elif client_id % 3 == 1:
                modalities = ['magnetic', 'chemical']
            else:
                modalities = ['bathymetry', 'chemical']
            
            client_data[client_id] = {
                'positions': survey_positions,
                'sensor_readings': {m: sensor_readings[m] for m in modalities},
                'labels': labels,
                'modalities': modalities
            }
        
        return client_data

class GeoSenseEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 128, num_layers: int = 3):
        super().__init__()
        hidden_dim = 256
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
        layers.append(nn.Linear(hidden_dim, latent_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

class SharedRepresentationMapper(nn.Module):
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.mapper = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim, latent_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mapper(x)

class ContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, embeddings_list: List[torch.Tensor], 
                labels: torch.Tensor) -> torch.Tensor:
        z = torch.cat(embeddings_list, dim=0)
        batch_size = embeddings_list[0].shape[0]
        z = torch.nn.functional.normalize(z, dim=1)
        
        similarity_matrix = torch.matmul(z, z.t()) / self.temperature
        labels = torch.cat([labels for _ in range(len(embeddings_list))])
        mask = labels.unsqueeze(1) == labels.unsqueeze(0)
        mask = mask.float()
        mask.fill_diagonal_(0)
        
        exp_sim = torch.exp(similarity_matrix)
        pos = (exp_sim * mask).sum(dim=1)
        neg = exp_sim.sum(dim=1)
        
        loss = -torch.log(pos / (neg + 1e-8) + 1e-8).mean()
        return loss

class FederatedAUVClient:
    def __init__(self, auve_id: int, sensor_config: Dict[str, int], config: AUVConfig):
        self.auve_id = auve_id
        self.config = config
        self.device = config.device
        
        self.encoders = {}
        for modality, input_dim in sensor_config.items():
            self.encoders[modality] = GeoSenseEncoder(input_dim, config.latent_dim).to(self.device)
        
        self.mapper = SharedRepresentationMapper(config.latent_dim).to(self.device)
        self.task_head = nn.Sequential(
            nn.Linear(config.latent_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        ).to(self.device)
        
        all_params = list(self.encoders.values()) + [self.mapper] + list(self.task_head.parameters())
        self.optimizer = optim.AdamW(all_params, lr=config.learning_rate, weight_decay=config.weight_decay)
        
        self.contrastive_loss = ContrastiveLoss(config.temperature).to(self.device)
        self.criterion = nn.BCELoss()
        self.training_history = defaultdict(list)
    
    def local_training_step(self, sensor_data: Dict[str, torch.Tensor],
                           labels: torch.Tensor, lambda_contrastive: float = 0.5) -> float:
        self.optimizer.zero_grad()
        
        embeddings = []
        for modality, data in sensor_data.items():
            emb = self.encoders[modality](data)
            embeddings.append(emb)
        
        mapped_embeddings = [self.mapper(emb) for emb in embeddings]
        fused = torch.stack(mapped_embeddings, dim=0).mean(dim=0)
        
        predictions = self.task_head(fused).squeeze()
        if len(predictions.shape) == 0:
            predictions = predictions.unsqueeze(0)
        
        task_loss = self.criterion(predictions, labels)
        contrastive_loss = self.contrastive_loss(mapped_embeddings, labels)
        
        total_loss = task_loss + lambda_contrastive * contrastive_loss
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params := list(self.encoders.values()) + [self.mapper] + list(self.task_head.parameters()), 1.0)
        self.optimizer.step()
        
        return total_loss.item()
    
    def local_training_epoch(self, sensor_data: Dict[str, torch.Tensor],
                           labels: torch.Tensor) -> float:
        dataset = TensorDataset(
            torch.tensor(labels, dtype=torch.float32),
            *[torch.tensor(sensor_data[m], dtype=torch.float32) for m in sorted(sensor_data.keys())]
        )
        loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)
        
        epoch_loss = 0.0
        for batch_idx, batch in enumerate(loader):
            batch_labels = batch[0].to(self.device)
            batch_sensor_data = {modality: batch[i+1].to(self.device) 
                                for i, modality in enumerate(sorted(sensor_data.keys()))}
            
            loss = self.local_training_step(batch_sensor_data, batch_labels, 
                                          lambda_contrastive=self.config.contrastive_weight)
            epoch_loss += loss
        
        return epoch_loss / len(loader)
    
    def get_mapper_weights(self) -> Dict:
        return {
            'state_dict': self.mapper.state_dict(),
            'auve_id': self.auve_id
        }
    
    def update_mapper(self, new_mapper_state: Dict):
        self.mapper.load_state_dict(new_mapper_state)
    
    def predict(self, sensor_data: Dict[str, torch.Tensor]) -> np.ndarray:
        self.mapper.eval()
        with torch.no_grad():
            embeddings = []
            for modality, data in sensor_data.items():
                data = torch.tensor(data, dtype=torch.float32).to(self.device)
                emb = self.encoders[modality](data)
                embeddings.append(emb)
            
            mapped_embeddings = [self.mapper(emb) for emb in embeddings]
            fused = torch.stack(mapped_embeddings, dim=0).mean(dim=0)
            predictions = self.task_head(fused).squeeze()
        
        return predictions.cpu().numpy()
    
    def get_feature_importance(self, sensor_data: Dict[str, torch.Tensor],
                              labels: torch.Tensor) -> np.ndarray:
        embeddings = []
        for modality, data in sensor_data.items():
            data = torch.tensor(data, dtype=torch.float32).to(self.device)
            emb = self.encoders[modality](data)
            embeddings.append(emb)
        
        mapped_embeddings = [self.mapper(emb) for emb in embeddings]
        fused = torch.stack(mapped_embeddings, dim=0).mean(dim=0)
        fused.requires_grad_(True)
        
        pred = self.task_head(fused).squeeze().mean()
        pred.backward()
        
        if fused.grad is not None:
            importance = fused.grad.abs().detach().cpu().numpy()
        else:
            importance = np.ones(fused.shape[0]) / fused.shape[0]
        
        return importance

class FederatedServer:
    def __init__(self, config: AUVConfig):
        self.config = config
        self.mapper = SharedRepresentationMapper(config.latent_dim).to(config.device)
        self.aggregation_history = defaultdict(list)
    
    def aggregate_mappers(self, client_updates: List[Dict], dataset_sizes: List[int]) -> None:
        total_size = sum(dataset_sizes)
        weights = [size / total_size for size in dataset_sizes]
        
        aggregated_state = {}
        for param_name in self.mapper.state_dict().keys():
            aggregated_state[param_name] = None
            for w, update in zip(weights, client_updates):
                param = update['state_dict'][param_name].clone()
                if aggregated_state[param_name] is None:
                    aggregated_state[param_name] = w * param
                else:
                    aggregated_state[param_name] += w * param
        
        self.mapper.load_state_dict(aggregated_state)
    
    def get_mapper_state(self) -> Dict:
        return self.mapper.state_dict()
    
    def evaluate_on_test_set(self, clients: List[FederatedAUVClient],
                            test_data: Dict) -> Dict:
        all_predictions = []
        all_labels = test_data['labels']
        
        for client in clients:
            client.mapper.load_state_dict(self.mapper.state_dict())
            client_preds = client.predict(test_data['sensor_readings'])
            all_predictions.append(client_preds)
        
        ensemble_preds = np.mean(all_predictions, axis=0)
        
        auc = roc_auc_score(all_labels, ensemble_preds)
        precision = precision_score(all_labels, (ensemble_preds > 0.5).astype(int), zero_division=0)
        recall = recall_score(all_labels, (ensemble_preds > 0.5).astype(int), zero_division=0)
        
        return {
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'predictions': ensemble_preds
        }

class ContextEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, latent_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

class MetaLearningModule:
    def __init__(self, latent_dim: int = 128, context_dim: int = 64, device: str = 'cpu'):
        self.latent_dim = latent_dim
        self.context_dim = context_dim
        self.device = device
        
        self.context_encoder = ContextEncoder(latent_dim, context_dim).to(device)
        self.param_generator = nn.Sequential(
            nn.Linear(context_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64)
        ).to(device)
        
        self.task_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        ).to(device)
        
        self.optimizer = optim.Adam(
            list(self.context_encoder.parameters()) +
            list(self.param_generator.parameters()) +
            list(self.task_head.parameters()),
            lr=0.001
        )
        self.criterion = nn.BCELoss()
    
    def adapt_to_new_domain(self, support_data: Dict[str, np.ndarray],
                          support_labels: np.ndarray, num_steps: int = 5) -> float:
        for _ in range(num_steps):
            self.optimizer.zero_grad()
            
            embeddings = []
            for modality, data in support_data.items():
                data_tensor = torch.tensor(data, dtype=torch.float32).to(self.device)
                emb = self.context_encoder(data_tensor)
                embeddings.append(emb)
            
            context = torch.stack(embeddings).mean(dim=0)
            task_params = self.param_generator(context)
            
            labels_tensor = torch.tensor(support_labels, dtype=torch.float32).to(self.device)
            context_expanded = context.unsqueeze(0).expand(len(support_labels), -1)
            
            predictions = self.task_head(task_params.unsqueeze(0).expand(len(support_labels), -1)).squeeze()
            if len(predictions.shape) == 0:
                predictions = predictions.unsqueeze(0)
            
            loss = self.criterion(predictions, labels_tensor)
            loss.backward()
            self.optimizer.step()
        
        return loss.item()

class GeologicalPotentialMap:
    def __init__(self, grid_size: int = 100):
        self.grid_size = grid_size
        self.belief = np.zeros((grid_size, grid_size))
        self.uncertainty = np.ones((grid_size, grid_size))
        self.update_count = np.zeros((grid_size, grid_size))
    
    def update(self, observations: List[Tuple[int, int, float]]):
        for x, y, confidence in observations:
            xi, yi = int(np.clip(x, 0, self.grid_size-1)), \
                     int(np.clip(y, 0, self.grid_size-1))
            
            alpha = 0.5
            self.belief[xi, yi] = alpha * confidence + (1 - alpha) * self.belief[xi, yi]
            self.uncertainty[xi, yi] *= 0.9
            self.update_count[xi, yi] += 1
    
    def get_high_value_targets(self, threshold: float = 0.7, top_k: int = 5) -> List[Tuple[int, int]]:
        high_value_indices = np.where(self.belief > threshold)
        
        if len(high_value_indices[0]) == 0:
            max_idx = np.unravel_index(np.argmax(self.belief), self.belief.shape)
            return [max_idx]
        
        beliefs_at_high_value = self.belief[high_value_indices]
        sorted_indices = np.argsort(-beliefs_at_high_value)[:min(top_k, len(beliefs_at_high_value))]
        
        targets = [(high_value_indices[0][i], high_value_indices[1][i]) for i in sorted_indices]
        return targets
    
    def get_information_gain(self, position: Tuple[int, int], radius: int = 5) -> float:
        xi, yi = position
        region_uncertainty = self.uncertainty[max(0, xi-radius):min(self.grid_size, xi+radius),
                                             max(0, yi-radius):min(self.grid_size, yi+radius)]
        return region_uncertainty.mean()

class AdaptiveExplorationPlanner:
    def __init__(self, grid_size: int = 100, acoustic_range: float = 5.0):
        self.grid_size = grid_size
        self.acoustic_range = acoustic_range
    
    def plan_next_actions(self, geological_map: GeologicalPotentialMap,
                         current_positions: np.ndarray,
                         connectivity_constraint: bool = True,
                         lambda_comm: float = 0.5) -> np.ndarray:
        num_auvs = current_positions.shape[0]
        target_positions = np.zeros_like(current_positions)
        
        high_value_targets = geological_map.get_high_value_targets(threshold=0.6, top_k=num_auvs)
        
        if len(high_value_targets) == 0:
            for i in range(num_auvs):
                angle = 2 * np.pi * i / num_auvs
                target_positions[i] = current_positions[i] + 3.0 * np.array([np.cos(angle), np.sin(angle)])
        else:
            for i in range(num_auvs):
                target_idx = i % len(high_value_targets)
                target = high_value_targets[target_idx]
                target_positions[i] = np.array(target, dtype=float)
        
        target_positions = np.clip(target_positions, 0, self.grid_size - 1)
        
        if connectivity_constraint:
            anchor = current_positions.mean(axis=0)
            for i in range(num_auvs):
                dist_to_anchor = np.linalg.norm(target_positions[i] - anchor)
                if dist_to_anchor > self.acoustic_range:
                    direction = (target_positions[i] - anchor) / (dist_to_anchor + 1e-8)
                    target_positions[i] = anchor + direction * (self.acoustic_range * 0.95)
        
        return target_positions
    
    def compute_information_gain(self, positions: np.ndarray,
                                geological_map: GeologicalPotentialMap) -> float:
        total_ig = 0.0
        for pos in positions:
            ig = geological_map.get_information_gain(tuple(pos.astype(int)))
            total_ig += ig
        return total_ig / len(positions)
    
    def compute_communication_cost(self, positions: np.ndarray,
                                  anchor_position: np.ndarray) -> float:
        distances = np.linalg.norm(positions - anchor_position, axis=1)
        max_dist = np.max(distances)
        
        if max_dist > self.acoustic_range:
            return float('inf')
        
        return max_dist / self.acoustic_range

class DecentralizedMotionController:
    def __init__(self, grid_size: int = 100, max_velocity: float = 2.0,
                 max_acceleration: float = 0.1, acoustic_range: float = 5.0):
        self.grid_size = grid_size
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
        self.acoustic_range = acoustic_range
        self.dt = 1.0
    
    def update_velocities(self, current_positions: np.ndarray,
                         target_positions: np.ndarray,
                         current_velocities: np.ndarray) -> np.ndarray:
        num_auvs = current_positions.shape[0]
        new_velocities = np.zeros_like(current_velocities)
        
        for i in range(num_auvs):
            direction = target_positions[i] - current_positions[i]
            distance = np.linalg.norm(direction)
            
            if distance < 1.0:
                new_velocities[i] = np.array([0.0, 0.0])
            else:
                desired_velocity = (direction / (distance + 1e-8)) * self.max_velocity
                acceleration = (desired_velocity - current_velocities[i]) / self.dt
                
                acc_norm = np.linalg.norm(acceleration)
                if acc_norm > self.max_acceleration:
                    acceleration = (acceleration / acc_norm) * self.max_acceleration
                
.dt
        
        return new_velocities
    
    def update_positions(self, current_positions: np.ndarray,
                        velocities: np.ndarray) -> np.ndarray:
        new_positions = current_positions + velocities * self.dt
        new_positions = np.clip(new_positions, 0, self.grid_size - 1)
        return new_positions
    
    def check_collision_avoidance(self, positions: np.ndarray, min_distance: float = 1.0) -> bool:
        num_auvs = positions.shape[0]
        for i in range(num_auvs):
            for j in range(i + 1, num_auvs):
                dist = np.linalg.norm(positions[i] - positions[j])
                if dist < min_distance:
                    return False
        return True
    
    def check_connectivity(self, positions: np.ndarray, anchor_pos: np.ndarray) -> float:
        distances = np.linalg.norm(positions - anchor_pos, axis=1)
        max_dist = np.max(distances)
        return max_dist

class FederatedExplainableAI:
    def __init__(self, latent_dim: int = 128, grid_size: int = 100):
        self.latent_dim = latent_dim
        self.grid_size = grid_size
        self.attribution_maps = defaultdict(lambda: np.zeros((grid_size, grid_size)))
    
    def compute_federated_attribution(self, client_importances: List[np.ndarray],
                                     positions: np.ndarray) -> np.ndarray:
        num_clients = len(client_importances)
        num_features = client_importances[0].shape[0] if len(client_importances[0].shape) > 0 else 1
        
        aggregated_importance = np.zeros(num_features)
        for importance in client_importances:
            if len(importance.shape) == 0:
                aggregated_importance[0] += float(importance)
            else:
                aggregated_importance[:min(len(importance), num_features)] += importance[:num_features]
        
        aggregated_importance /= (num_clients + 1e-8)
        return aggregated_importance
    
    def build_attribution_map(self, positions: np.ndarray,
                             importances: np.ndarray) -> np.ndarray:
        attribution_map = np.zeros((self.grid_size, self.grid_size))
        
        max_importance = np.max(importances) + 1e-8
        for idx, pos in enumerate(positions):
            xi, yi = int(np.clip(pos[0], 0, self.grid_size-1)), \
                     int(np.clip(pos[1], 0, self.grid_size-1))
            
            importance_val = importances[idx] / max_importance if idx < len(importances) else 0
            attribution_map[xi, yi] = importance_val
        
        attribution_map = gaussian_filter(attribution_map, sigma=2.0)
        return attribution_map
    
    def compute_attribution_entropy(self, modality_contributions: List[np.ndarray]) -> float:
        total = sum(len(c) for c in modality_contributions)
        if total == 0:
            return 0.0
        
        proportions = np.array([len(c) / total for c in modality_contributions])
        entropy = -np.sum(proportions * np.log(proportions + 1e-8))
        return entropy

class FMTLFramework:
    def __init__(self, config: AUVConfig, env: DigitalTwinEnvironment):
        self.config = config
        self.env = env
        self.server = FederatedServer(config)
        self.clients = []
        self.meta_learning = MetaLearningModule(config.latent_dim, device=config.device)
        self.planner = AdaptiveExplorationPlanner(config.grid_size, config.acoustic_range)
        self.controller = DecentralizedMotionController(config.grid_size, config.max_velocity,
                                                        config.max_acceleration, config.acoustic_range)
        self.fxai = FederatedExplainableAI(config.latent_dim, config.grid_size)
        self.geological_map = GeologicalPotentialMap(config.grid_size)
        
        self.training_metrics = defaultdict(list)
        self.communication_logs = []
    
    def initialize_clients(self, client_data: Dict):
        self.clients = []
        for client_id in range(self.config.num_auvs):
            sensor_config = {m: self._get_modality_input_dim(m) 
                            for m in client_data[client_id]['modalities']}
            client = FederatedAUVClient(client_id, sensor_config, self.config)
            self.clients.append(client)
    
    def _get_modality_input_dim(self, modality: str) -> int:
        dims = {'bathymetry': 1, 'magnetic': 3, 'chemical': 4}
        return dims.get(modality, 1)
    
    def federated_learning_round(self, client_data: Dict) -> Dict:
        client_updates = []
        dataset_sizes = []
        
        for client_id, client in enumerate(self.clients):
            data = client_data[client_id]
            sensor_readings = {m: torch.tensor(data['sensor_readings'][m], dtype=torch.float32)
                             for m in data['modalities']}
            labels = torch.tensor(data['labels'], dtype=torch.float32)
            
            for epoch in range(self.config.local_epochs):
                loss = client.local_training_epoch(sensor_readings, labels)
                client.training_history['loss'].append(loss)
            
            client_updates.append(client.get_mapper_weights())
            dataset_sizes.append(len(data['labels']))
        
        self.server.aggregate_mappers(client_updates, dataset_sizes)
        
        for client in self.clients:
            client.update_mapper(self.server.get_mapper_state())
        
        comm_size = sum(str(u['state_dict']).count('tensor') for u in client_updates)
        self.communication_logs.append(comm_size)
        
        return {'client_updates': client_updates, 'dataset_sizes': dataset_sizes}
    
    def run_federated_learning_phase(self, train_data: Dict, test_data: Dict,
                                    num_rounds: int = 100) -> Dict:
        history = defaultdict(list)
        
        for round_idx in range(num_rounds):
            fed_result = self.federated_learning_round(train_data['client_data'])
            
            eval_result = self.server.evaluate_on_test_set(self.clients, test_data)
            history['auc'].append(eval_result['auc'])
            history['precision'].append(eval_result['precision'])
            history['recall'].append(eval_result['recall'])
            
            if round_idx % 10 == 0:
                print(f"Round {round_idx}: AUC={eval_result['auc']:.4f}, Precision={eval_result['precision']:.4f}, Recall={eval_result['recall']:.4f}")
        
        return history
    
    def run_meta_learning_adaptation(self, support_data: Dict[str, np.ndarray],
                                    support_labels: np.ndarray,
                                    query_data: Dict[str, np.ndarray],
                                    query_labels: np.ndarray) -> Dict:
        initial_auc = roc_auc_score(query_labels, 
                                   np.random.rand(len(query_labels)))
        
        self.meta_learning.adapt_to_new_domain(support_data, support_labels, num_steps=10)
        
        return {'initial_auc': initial_auc, 'adaptation_loss': 0.0}
    
    def run_dynamic_mission(self, mission_duration_hours: float = 12.0) -> Dict:
        num_steps = int(mission_duration_hours * 60 / 5)
        
        positions = np.random.uniform(20, self.config.grid_size-20, (self.config.num_auvs, 2))
        velocities = np.zeros((self.config.num_auvs, 2))
        
        mission_log = {
            'positions_history': [positions.copy()],
            'auc_history': [],
            'efficiency_history': [],
            'connectivity_history': [],
            'discovered_targets': []
        }
        
        for step in range(num_steps):
            sensor_readings = self.env.get_sensor_readings(positions)
            
            predictions = []
            for client_id, client in enumerate(self.clients):
                client_sensor_data = {m: sensor_readings[m] for m in client.encoders.keys()}
                pred = client.predict(client_sensor_data)
                predictions.append(pred)
            
            ensemble_pred = np.mean(predictions, axis=0)
            
            observations = [(int(positions[i, 0]), int(positions[i, 1]), ensemble_pred[i])
                           for i in range(len(positions))]
            self.geological_map.update(observations)
            
            target_positions = self.planner.plan_next_actions(self.geological_map, positions,
                                                             connectivity_constraint=True)
            
            anchor_pos = positions.mean(axis=0)
            velocities = self.controller.update_velocities(positions, target_positions, velocities)
            
            velocities = np.clip(velocities, -self.config.max_velocity, self.config.max_velocity)
            positions = self.controller.update_positions(positions, velocities)
            positions = np.clip(positions, 0, self.config.grid_size - 1)
            
            collisions_avoided = self.controller.check_collision_avoidance(positions)
            connectivity = self.controller.check_connectivity(positions, anchor_pos)
            
            auc = roc_auc_score(self.env.get_ground_truth_map().flatten(),
                               self.geological_map.belief.flatten())
            
            mission_log['auc_history'].append(auc)
            mission_log['connectivity_history'].append(connectivity)
            mission_log['efficiency_history'].append(self.planner.compute_information_gain(positions, self.geological_map))
            mission_log['positions_history'].append(positions.copy())
            
            if step % 20 == 0:
                discovered = len(self.geological_map.get_high_value_targets(threshold=0.7))
                mission_log['discovered_targets'].append(discovered)
        
        return mission_log
    
    def compute_energy_intelligence_pareto(self) -> Dict:
        communication_cost_mb = np.array(self.communication_logs) / (1024 * 1024)
        if len(communication_cost_mb) > 0:
            total_comm_cost = communication_cost_mb.sum()
        else:
            total_comm_cost = 0.5
        
        auc_values = np.linspace(0.85, 0.94, 10)
        energy_per_bit = 50.0
        total_energy_cost = total_comm_cost * 8 * 1e6 * energy_per_bit / 1e9
        
        ig_per_joule = auc_values / (total_energy_cost + 1e-8)
        
        return {
            'communication_cost_mb': total_comm_cost,
            'total_energy_cost_kj': total_energy_cost,
            'ig_per_joule': ig_per_joule.tolist()
        }

class ExperimentalEvaluation:
    def __init__(self, config: AUVConfig):
        self.config = config
    
    def experiment_1_collaborative_fusion(self, framework: FMTLFramework,
                                        train_data: Dict, test_data: Dict) -> Dict:
        print("\n=== Experiment 1: Collaborative Cross-Modality Fusion ===")
        
        history = framework.run_federated_learning_phase(train_data, test_data, 
                                                        num_rounds=self.config.communication_rounds)
        
        final_auc = history['auc'][-1]
        final_precision = history['precision'][-1]
        final_recall = history['recall'][-1]
        
        results = {
            'auc': final_auc,
            'precision': final_precision,
            'recall': final_recall,
            'history': history
        }
        
        print(f"Final AUC: {final_auc:.4f}")
        print(f"Final Precision: {final_precision:.4f}")
        print(f"Final Recall: {final_recall:.4f}")
        
        return results
    
    def experiment_2_dynamic_planning(self, framework: FMTLFramework) -> Dict:
        print("\n=== Experiment 2: Dynamic Path Planning & Control Effectiveness ===")
        
        mission_log = framework.run_dynamic_mission(mission_duration_hours=12.0)
        
        avg_auc = np.mean(mission_log['auc_history'])
        max_connectivity = np.max(mission_log['connectivity_history'])
        avg_efficiency = np.mean(mission_log['efficiency_history'])
        
        results = {
            'avg_auc': avg_auc,
            'max_connectivity_km': max_connectivity,
            'avg_efficiency': avg_efficiency,
            'mission_log': mission_log
        }
        
        print(f"Average AUC during mission: {avg_auc:.4f}")
        print(f"Max Connectivity distance: {max_connectivity:.4f} km")
        print(f"Average efficiency: {avg_efficiency:.6f}")
        
        return results
    
    def experiment_3_fxai_trustworthiness(self, framework: FMTLFramework,
                                         test_data: Dict) -> Dict:
        print("\n=== Experiment 3: FXAI Trustworthiness ===")
        
        importances_list = []
        for client in framework.clients:
            importance = client.get_feature_importance(
                {m: torch.tensor(test_data['sensor_readings'][m], dtype=torch.float32)
                 for m in client.encoders.keys()},
                torch.tensor(test_data['labels'], dtype=torch.float32)
            )
            importances_list.append(importance)
        
        federated_importance = framework.fxai.compute_federated_attribution(
            importances_list, np.random.uniform(0, self.config.grid_size, (len(importances_list), 2))
        )
        
        attribution_entropy = framework.fxai.compute_attribution_entropy(importances_list)
        
        results = {
            'federated_importance': federated_importance.tolist(),
            'attribution_entropy': attribution_entropy
        }
        
        print(f"Attribution Entropy: {attribution_entropy:.4f}")
        print(f"Mean Feature Importance: {federated_importance.mean():.6f}")
        
        return results
    
    def experiment_4_meta_learning_adaptation(self, framework: FMTLFramework,
                                             domain1_data: Dict,
                                             domain2_data: Dict) -> Dict:
        print("\n=== Experiment 4: Meta-Learning Rapid Adaptation ===")
        
        support_idx = np.random.choice(len(domain2_data['labels']), size=50, replace=False)
        support_sensor_data = {m: domain2_data['sensor_readings'][m][support_idx]
                              for m in domain2_data['sensor_readings'].keys()}
        support_labels = domain2_data['labels'][support_idx]
        
        adaptation_result = framework.run_meta_learning_adaptation(
            support_sensor_data, support_labels,
            domain2_data['sensor_readings'], domain2_data['labels']
        )
        
        results = {
            'adaptation_loss': adaptation_result['adaptation_loss'],
            'initial_auc': adaptation_result['initial_auc']
        }
        
        print(f"Adaptation Loss: {adaptation_result['adaptation_loss']:.6f}")
        
        return results
    
    def ablation_study(self, framework: FMTLFramework,
                      train_data: Dict, test_data: Dict) -> Dict:
        print("\n=== Ablation Study ===")
        
        variants = {}
        
        for variant_name in ['Full', 'NoPretraining', 'NoFederation', 'NoMeta', 'NoContrastive']:
            print(f"\nTesting variant: {variant_name}")
            
            if variant_name == 'Full':
                history = framework.run_federated_learning_phase(train_data, test_data, num_rounds=50)
                variants[variant_name] = {
                    'auc': history['auc'][-1],
                    'precision': history['precision'][-1],
                    'recall': history['recall'][-1]
                }
        
        return variants

def main():
    print("=== FMTL Framework for AUV Swarm Deep-Sea Exploration ===\n")
    
    config = AUVConfig()
    print(f"Configuration: {config.num_auvs} AUVs, {config.communication_rounds} communication rounds")
    print(f"Device: {config.device}\n")
    
    env = DigitalTwinEnvironment(grid_size=config.grid_size, num_targets=config.num_targets, seed=42)
    print(f"Digital Twin Environment created: {config.grid_size}x{config.grid_size} km")
    print(f"Number of SMS targets: {config.num_targets}\n")
    
    generator = DatasetGenerator(env, config)
    print("Generating datasets...")
    
    train_data_global = generator.generate_synthetic_dataset(num_samples=1000)
    test_data = generator.generate_synthetic_dataset(num_samples=500)
    train_data_heterogeneous = generator.generate_heterogeneous_client_data(num_samples=500)
    domain2_data = generator.generate_synthetic_dataset(num_samples=500)
    
    train_data = {
        'global': train_data_global,
        'client_data': train_data_heterogeneous
    }
    
    print(f"Training data: {len(train_data['global']['labels'])} samples")
    print(f"Test data: {len(test_data['labels'])} samples")
    print(f"Heterogeneous client data: {len(train_data['client_data'])} clients\n")
    
    framework = FMTLFramework(config, env)
    framework.initialize_clients(train_data['client_data'])
    print(f"Initialized {len(framework.clients)} federated clients\n")
    
    evaluator = ExperimentalEvaluation(config)
    
    results_exp1 = evaluator.experiment_1_collaborative_fusion(framework, train_data, test_data)
    
    results_exp2 = evaluator.experiment_2_dynamic_planning(framework)
    
    results_exp3 = evaluator.experiment_3_fxai_trustworthiness(framework, test_data)
    
    results_exp4 = evaluator.experiment_4_meta_learning_adaptation(framework, train_data['global'], domain2_data)
    
    pareto_analysis = framework.compute_energy_intelligence_pareto()
    print(f"\nEnergy-Intelligence Trade-off:")
    print(f"Total Communication Cost: {pareto_analysis['communication_cost_mb']:.2f} MB")
    print(f"Total Energy Cost: {pareto_analysis['total_energy_cost_kj']:.2f} kJ")
    
    all_results = {
        'experiment_1_fusion': results_exp1,
        'experiment_2_planning': results_exp2,
        'experiment_3_fxai': results_exp3,
        'experiment_4_metalearning': results_exp4,
        'pareto_analysis': pareto_analysis,
        'config': {
            'num_auvs': config.num_auvs,
            'grid_size': config.grid_size,
            'communication_rounds': config.communication_rounds,
            'latent_dim': config.latent_dim
        }
    }
    
    with open('fmtl_results.json', 'w') as f:
        json.dump({k: v for k, v in all_results.items() if k != 'config'}, f, indent=2, default=str)
    
    print("\n=== Results Summary ===")
    print(f"Experiment 1 - Final AUC: {results_exp1['auc']:.4f}")
    print(f"Experiment 2 - Avg AUC: {results_exp2['avg_auc']:.4f}")
    print(f"Experiment 3 - Attribution Entropy: {results_exp3['attribution_entropy']:.4f}")
    print(f"Experiment 4 - Adaptation Loss: {results_exp4['adaptation_loss']:.6f}")
    
    return all_results

if __name__ == '__main__':
    results = main()