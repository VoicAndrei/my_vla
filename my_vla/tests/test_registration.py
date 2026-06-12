from lerobot.configs import PreTrainedConfig


def test_my_vla_registered():
    import lerobot.policies.my_vla.configuration_my_vla  # noqa: F401 (registration side-effect)

    assert "my_vla" in PreTrainedConfig.get_known_choices()
    cfg_cls = PreTrainedConfig.get_choice_class("my_vla")
    assert cfg_cls.__name__ == "MyVlaConfig"


def test_my_vla_config_defaults():
    from lerobot.policies.my_vla.configuration_my_vla import MyVlaConfig

    cfg = MyVlaConfig()
    assert cfg.chunk_size == 50
    assert cfg.n_action_steps == 50
    assert cfg.action_delta_indices == list(range(50))
    assert cfg.observation_delta_indices is None
    assert cfg.get_scheduler_preset() is None
