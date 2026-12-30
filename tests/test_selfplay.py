import chess
import numpy as np
import pytest

from environment.move_encoder import ACTION_SIZE
from search.mcts import MCTS
from selfplay.game_runner import SelfPlayConfig, TrainingSample, play_self_play_game
from selfplay.replay_buffer import ReplayBuffer
from selfplay.selfplay import run_self_play


class UniformEvaluator:
    def __call__(self, board):
        return np.zeros(ACTION_SIZE, dtype=np.float32), 0.0


def make_mcts():
    return MCTS(UniformEvaluator(), seed=17)


def test_temperature_schedule():
    config = SelfPlayConfig(temperature_moves=4, temperature_initial=1.0, temperature_after=0.1)
    assert config.temperature_for_ply(0) == 1.0
    assert config.temperature_for_ply(3) == 1.0
    assert config.temperature_for_ply(4) == 0.1


def test_self_play_game_creates_valid_training_samples():
    config = SelfPlayConfig(
        num_simulations=2,
        max_plies=4,
        temperature_moves=4,
        add_root_noise=False,
    )
    game = play_self_play_game(make_mcts(), config)

    assert game.plies == 4
    assert game.termination == "MAX_PLIES"
    assert game.result == "1/2-1/2"
    assert len(game.samples) == 4
    for sample in game.samples:
        assert sample.state.shape == (18, 8, 8)
        assert sample.policy.shape == (ACTION_SIZE,)
        assert np.isclose(sample.policy.sum(), 1.0)
        assert sample.value == 0.0


def test_self_play_uses_only_legal_moves():
    config = SelfPlayConfig(num_simulations=2, max_plies=6, add_root_noise=True)
    game = play_self_play_game(make_mcts(), config)

    board = chess.Board()
    for uci in game.moves_uci:
        move = chess.Move.from_uci(uci)
        assert move in board.legal_moves
        board.push(move)


def test_self_play_rejects_terminal_starting_position():
    board = chess.Board()
    for san in ("f3", "e5", "g4", "Qh4#"):
        board.push_san(san)

    with pytest.raises(ValueError, match="terminal"):
        play_self_play_game(make_mcts(), starting_fen=board.fen())


def test_replay_buffer_add_sample_and_sample_batch():
    buffer = ReplayBuffer(capacity=10, seed=4)
    policy = np.zeros(ACTION_SIZE, dtype=np.float32)
    policy[0] = 1.0
    sample = TrainingSample(
        state=np.zeros((18, 8, 8), dtype=np.float32),
        policy=policy,
        value=0.0,
    )
    buffer.add(sample)
    buffer.add(sample)

    batch = buffer.sample_batch(2)
    assert batch["states"].shape == (2, 18, 8, 8)
    assert batch["policies"].shape == (2, ACTION_SIZE)
    assert batch["values"].shape == (2,)
    assert np.allclose(batch["policies"].sum(axis=1), 1.0)


def test_replay_buffer_capacity_evicts_oldest():
    buffer = ReplayBuffer(capacity=2, seed=2)
    for value in (-1.0, 0.0, 1.0):
        policy = np.zeros(ACTION_SIZE, dtype=np.float32)
        policy[0] = 1.0
        buffer.add(TrainingSample(np.zeros((18, 8, 8)), policy, value))

    assert len(buffer) == 2
    values = sorted(float(item.value) for item in buffer._samples)
    assert values == [0.0, 1.0]


def test_replay_buffer_save_and_load(tmp_path):
    buffer = ReplayBuffer(capacity=8, seed=5)
    policy = np.zeros(ACTION_SIZE, dtype=np.float32)
    policy[move_index := 123] = 1.0
    buffer.add(TrainingSample(np.ones((18, 8, 8)), policy, 1.0))

    path = tmp_path / "replay.npz"
    buffer.save(path)
    restored = ReplayBuffer.load(path, seed=5)

    assert len(restored) == 1
    batch = restored.sample_batch(1)
    assert np.allclose(batch["states"], 1.0)
    assert batch["policies"][0, move_index] == pytest.approx(1.0)
    assert batch["values"][0] == pytest.approx(1.0)


def test_run_self_play_fills_buffer():
    buffer = ReplayBuffer(capacity=32, seed=8)
    games = run_self_play(
        make_mcts(),
        num_games=2,
        config=SelfPlayConfig(num_simulations=1, max_plies=3, add_root_noise=False),
        replay_buffer=buffer,
    )

    assert len(games) == 2
    assert len(buffer) == 6
