
from replay_buffer import ReplayBuffer, ReplayBufferNumpy
import numpy as np
import time
import pickle
from collections import deque
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# Huber loss

def huber_loss(y_true, y_pred, delta=1.0):
    """
    PyTorch implementation for Huber loss (per-element, not reduced).
    loss = {
        0.5 * (y_true - y_pred)**2 if abs(y_true - y_pred) < delta
        delta * (abs(y_true - y_pred) - 0.5 * delta) otherwise
    }
    """
    error = y_true - y_pred
    abs_error = torch.abs(error)
    quad = 0.5 * error ** 2
    lin = delta * (abs_error - 0.5 * delta)
    return torch.where(abs_error < delta, quad, lin)


def mean_huber_loss(y_true, y_pred, delta=1.0):
    """Mean Huber loss."""
    return huber_loss(y_true, y_pred, delta).mean()

# Base Agent
class Agent:
    """Base class for all agents (PyTorch version)."""

    def __init__(self, board_size=10, frames=2, buffer_size=10000,
                 gamma=0.99, n_actions=3, use_target_net=True,
                 version=''):
        """
        Parameters
        ----------
        board_size : int
            The env board size, keep > 6
        frames : int
            Number of frames stacked in the state
        buffer_size : int
            Replay buffer size
        gamma : float
            Discount factor (< 1 for convergence)
        n_actions : int
            Number of actions available in env
        use_target_net : bool
            Whether to use target network
        version : str
            Model version string (used to load JSON config for NN agents)
        """
        self._board_size = board_size
        self._n_frames = frames
        self._buffer_size = buffer_size
        self._n_actions = n_actions
        self._gamma = gamma
        self._use_target_net = use_target_net
        # state shape: (H, W, C) = (board_size, board_size, n_frames)
        self._input_shape = (self._board_size, self._board_size, self._n_frames)
        # reset buffer also initializes the buffer
        self.reset_buffer()
        self._board_grid = np.arange(0, self._board_size ** 2) \
                             .reshape(self._board_size, -1)
        self._version = version

    def get_gamma(self):
        """Return the agent's gamma value."""
        return self._gamma

    def reset_buffer(self, buffer_size=None):
        """
        Reset current buffer.

        If buffer_size is given, change the buffer size; otherwise keep it.
        """
        if buffer_size is not None:
            self._buffer_size = buffer_size
        self._buffer = ReplayBufferNumpy(self._buffer_size,
                                         self._board_size,
                                         self._n_frames,
                                         self._n_actions)

    def get_buffer_size(self):
        """Return the current buffer size."""
        return self._buffer.get_current_size()

    def add_to_buffer(self, board, action, reward, next_board, done, legal_moves):
        """Add one step to the replay buffer (same signature as TF)."""
        self._buffer.add_to_buffer(board, action, reward, next_board,
                                   done, legal_moves)

    def save_buffer(self, file_path='', iteration=None):
        """Save buffer to disk (pickle)."""
        if iteration is not None:
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0
        with open("{}/buffer_{:04d}".format(file_path, iteration), 'wb') as f:
            pickle.dump(self._buffer, f)

    def load_buffer(self, file_path='', iteration=None):
        """Load buffer from disk (pickle)."""
        if iteration is not None:
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0
        with open("{}/buffer_{:04d}".format(file_path, iteration), 'rb') as f:
            self._buffer = pickle.load(f)

    def _point_to_row_col(self, point):
        """Convert flattened index to (row, col)."""
        return (point // self._board_size, point % self._board_size)

    def _row_col_to_point(self, row, col):
        """Convert (row, col) to flattened index."""
        return row * self._board_size + col

# DQN network built from JSON config

class DQNNetFromConfig(nn.Module):
    """
    DQN network that mirrors the Keras model built from model_config JSON.

    It reads the "model" dict in the JSON, which can contain:
      - Conv2D / Conv2D_1 / Conv2D_2...
      - Flatten
      - Dense_x (e.g. Dense_1 for action_prev_dense)

    Then adds a final Linear layer 'action_values' with n_actions outputs.
    """

    def __init__(self, board_size, n_frames, n_actions, model_config):
        super().__init__()
        self.board_size = board_size
        self.n_frames = n_frames
        self.n_actions = n_actions

        #model_config from the JSON.
        self._layer_specs = model_config

        #construct layers dynamically
        self.layers = nn.ModuleList()
        self.layer_types = []       # "conv", "flatten", "dense"
        self.activations = []       # "relu", None, etc.

        #Track spatial dimensions and channels to size the first Dense properly.
        c_in = n_frames
        h = w = board_size
        prev_units = None
        self.action_prev_dense = None

        for name, params in self._layer_specs.items():
            if 'Conv2D' in name:
                filters = params['filters']
                k_h, k_w = params['kernel_size']
                act_name = params.get('activation', None)
                padding_type = params.get('padding', 'valid').lower()
                if padding_type == 'same':
                    pad_h = k_h // 2
                    pad_w = k_w // 2
                    padding = (pad_h, pad_w)
                    h_out, w_out = h, w
                else:
                    # valid padding
                    padding = 0
                    h_out = h - k_h + 1
                    w_out = w - k_w + 1
                conv = nn.Conv2d(c_in, filters, kernel_size=(k_h, k_w), padding=padding)
                self.layers.append(conv)
                self.layer_types.append("conv")
                self.activations.append(act_name)

                # update sizes
                c_in, h, w = filters, h_out, w_out
                prev_units = None  # not dense yet

            elif 'Flatten' in name:
                # just mark flatten; no parameters
                self.layers.append(nn.Identity())
                self.layer_types.append("flatten")
                self.activations.append(None)
                prev_units = c_in * h * w

            elif 'Dense' in name:
                units = params['units']
                act_name = params.get('activation', None)
                # if prev layer was flatten, prev_units computed as c_in * h * w
                if prev_units is None:
                    raise ValueError("Dense layer encountered before size is known.")
                dense = nn.Linear(prev_units, units)
                self.layers.append(dense)
                self.layer_types.append("dense")
                self.activations.append(act_name)

                # keep reference if this is action_prev_dense
                layer_name = params.get('name', '')
                if layer_name == 'action_prev_dense':
                    self.action_prev_dense = dense

                prev_units = units

        # Final output layer: linear, size = n_actions
        if prev_units is None:
            prev_units = c_in * h * w
        self.action_values = nn.Linear(prev_units, n_actions)

    def forward(self, x):
        """
        x: (N, H, W, C) in "channels_last" format, like Keras.
        We permute to NCHW for PyTorch, then apply layers configured from JSON.
        """
        # Convert from (N, H, W, C) to (N, C, H, W)
        x = x.permute(0, 3, 1, 2)

        for layer, ltype, act_name in zip(self.layers, self.layer_types, self.activations):
            if ltype == "conv":
                x = layer(x)
                if act_name == 'relu':
                    x = F.relu(x)
            elif ltype == "flatten":
                x = torch.flatten(x, start_dim=1)
            elif ltype == "dense":
                x = layer(x)
                if act_name == 'relu':
                    x = F.relu(x)
            else:
                raise ValueError(f"Unknown layer type: {ltype}")

        # Final linear layer for Q-values
        x = self.action_values(x)  # linear activation 
        return x
    
# Deep Q-Learning Agent
class DeepQLearningAgent(Agent):
    """
    This agent learns the game via Q learning (now in PyTorch),
    mirroring the original TensorFlow/Keras DeepQLearningAgent.
    """

    def __init__(self, board_size=10, frames=4, buffer_size=10000,
                 gamma=0.99, n_actions=3, use_target_net=True,
                 version=''):
        super().__init__(board_size=board_size,
                         frames=frames,
                         buffer_size=buffer_size,
                         gamma=gamma,
                         n_actions=n_actions,
                         use_target_net=use_target_net,
                         version=version)
        self.device = torch.device("cpu")
        self.reset_models()

    #Model construction & reset 
    def reset_models(self):
        """
        Reset all the models by creating new graphs.
        Equivalent to TF's reset_models.
        """
        self._model = self._agent_model().to(self.device)
        # RMSprop(0.0005) 
        self._optimizer = optim.RMSprop(self._model.parameters(), lr=5e-4)

        if self._use_target_net:
            self._target_net = self._agent_model().to(self.device)
            self.update_target_net()

    def _agent_model(self):
        """
        Build the DQN network using model_config/<version>.json,
        exactly like TF's _agent_model does.
        """
        if not self._version:
            raise ValueError("version must be set to load model_config JSON.")

        with open(f'model_config/{self._version}.json', 'r') as f:
            m = json.loads(f.read())

        model_cfg = m['model']
        model = DQNNetFromConfig(self._board_size,
                                 self._n_frames,
                                 self._n_actions,
                                 model_cfg)
        return model

    #Input prep / normalization 
    def _normalize_board(self, board):
        """
        Same normalization as original TF
        """
        return board.astype(np.float32) / 4.0

    def _prepare_input(self, board):
        """
        Reshape input and normalize. 
        """
        if board.ndim == 3:
            board = board.reshape((1,) + self._input_shape)
        board = self._normalize_board(board.copy())
        return board.copy()

    def _numpy_to_tensor(self, board):
        board = self._prepare_input(board)
        return torch.from_numpy(board).float().to(self.device)

    def _get_model_outputs(self, board, model=None):
        #Get action values from the DQN model
        if model is None:
            model = self._model
        model.eval()
        with torch.no_grad():
            x = self._numpy_to_tensor(board)
            outputs = model(x).cpu().numpy()
        return outputs

    #Acting 
    def move(self, board, legal_moves, value=None):
        """
        Get the action with maximum Q value, masking illegal moves with -inf.
        """
        model_outputs = self._get_model_outputs(board, self._model)
        masked = np.where(legal_moves == 1, model_outputs, -np.inf)
        return np.argmax(masked, axis=1)

    def get_action_proba(self, board, values=None):
        """
        Returns action probabilities via softmax on Q-values,
        same as TF get_action_proba.
        """
        model_outputs = self._get_model_outputs(board, self._model)
        model_outputs = np.clip(model_outputs, -10, 10)
        model_outputs = model_outputs - model_outputs.max(axis=1, keepdims=True)
        model_outputs = np.exp(model_outputs)
        model_outputs = model_outputs / model_outputs.sum(axis=1, keepdims=True)
        return model_outputs

    #Weights
    def set_weights_trainable(self):
        """
        Freeze all parameters except the 'action_prev_dense' and 'action_values'
        layers, similar to TF's set_weights_trainable.
        """
        for p in self._model.parameters():
            p.requires_grad = False

        # unfreeze the action_prev_dense and action_values layers
        if hasattr(self._model, "action_prev_dense") and self._model.action_prev_dense is not None:
            for p in self._model.action_prev_dense.parameters():
                p.requires_grad = True

        for p in self._model.action_values.parameters():
            p.requires_grad = True

        # recreate optimizer to only optimize trainable params
        self._optimizer = optim.RMSprop(
            filter(lambda p: p.requires_grad, self._model.parameters()),
            lr=5e-4
        )

    #Save / load 
    def save_model(self, file_path='', iteration=None):
        """
        Save current model weights. TF saves .h5; here we save .pth state_dicts.
        """
        if iteration is not None:
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0
        torch.save(self._model.state_dict(),
                   f"{file_path}/model_{iteration:04d}.pth")
        if self._use_target_net:
            torch.save(self._target_net.state_dict(),
                       f"{file_path}/model_{iteration:04d}_target.pth")

    def load_model(self, file_path='', iteration=None):
        """
        Load existing models (if available). Mirrors TF load_model behaviour.
        """
        if iteration is not None:
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0
        self._model.load_state_dict(
            torch.load(f"{file_path}/model_{iteration:04d}.pth",
                       map_location=self.device)
        )
        if self._use_target_net:
            self._target_net.load_state_dict(
                torch.load(f"{file_path}/model_{iteration:04d}_target.pth",
                           map_location=self.device)
            )

    def print_models(self):
        """Print the current models."""
        print('Training Model')
        print(self._model)
        if self._use_target_net:
            print('Target Network')
            print(self._target_net)

    #training 

    def train_agent(self, batch_size=32, num_games=1, reward_clip=False):
        """
        Train the model by sampling from buffer and return the loss.
          - sample (s, a, r, next_s, done, legal_moves)
          - compute discounted_reward = r + gamma * max_a' Q_target(next_s, a')
          - construct target = Q(s) with only the chosen action updated
          - train on (s, target) with Huber loss
        """
        s, a, r, next_s, done, legal_moves = self._buffer.sample(batch_size)
        if reward_clip:
            r = np.sign(r)
        #Ensure done has shape 
        if done.ndim == 1:
            done = done.reshape(-1, 1)
        #compute discounted reward using target net (
        current_model = self._target_net if self._use_target_net else self._model
        next_model_outputs = self._get_model_outputs(next_s, current_model)
        # mask illegal moves
        masked_next = np.where(legal_moves == 1, next_model_outputs, -np.inf)
        max_next = np.max(masked_next, axis=1, keepdims=True)
        #no -inf or NaN
        max_next[~np.isfinite(max_next)] = 0.0
        discounted_reward = r + (self._gamma * max_next) * (1 - done)
        #create target Q
        target = self._get_model_outputs(s, self._model)
        target = (1 - a) * target + a * discounted_reward
        #train step in PyTorch
        self._model.train()
        self._optimizer.zero_grad()
        s_tensor = self._numpy_to_tensor(s)  # includes normalization
        target_tensor = torch.from_numpy(target.astype(np.float32)).to(self.device)
        q_pred = self._model(s_tensor)
        loss = mean_huber_loss(target_tensor, q_pred)
        loss.backward()
        self._optimizer.step()
        return float(loss.item())

    #target net utilities
    def update_target_net(self):
        """Update target network weights (like TF update_target_net)."""
        if self._use_target_net:
            self._target_net.load_state_dict(self._model.state_dict())

    def compare_weights(self):
        """Utility to check if model and target_net weights match."""
        if not self._use_target_net:
            print("Target network not in use.")
            return
        for (name1, p1), (name2, p2) in zip(self._model.named_parameters(),
                                            self._target_net.named_parameters()):
            same = torch.equal(p1, p2)
            print(f"Param {name1} vs {name2} match: {int(same)}")

    def copy_weights_from_agent(self, agent_for_copy):
        """
        Copy weights from another DeepQLearningAgent (for parallel training).
        """
        assert isinstance(agent_for_copy, DeepQLearningAgent), \
            "Agent type is required for copy"
        self._model.load_state_dict(agent_for_copy._model.state_dict())
        if self._use_target_net and hasattr(agent_for_copy, "_target_net"):
            self._target_net.load_state_dict(agent_for_copy._target_net.state_dict())