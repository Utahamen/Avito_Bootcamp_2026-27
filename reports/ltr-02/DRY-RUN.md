# Dry-run EXP-LTR-02

```text
## seed
classifier-s123 A {'train_days': [0], 'validation_day': 2} 1.0 model_seed=123 cat_multi 239 features {'depth': 7, 'learning_rate': 0.04168479878881253, 'l2_leaf_reg': 2.463144789589723, 'random_strength': 2.0975260312386657, 'iterations': 300} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
classifier-s123 B {'train_days': [0, 1], 'validation_day': 3} 1.0 model_seed=123 cat_multi 239 features {'depth': 7, 'learning_rate': 0.04168479878881253, 'l2_leaf_reg': 2.463144789589723, 'random_strength': 2.0975260312386657, 'iterations': 600} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
classifier-s2026 A {'train_days': [0], 'validation_day': 2} 1.0 model_seed=2026 cat_multi 239 features {'depth': 7, 'learning_rate': 0.04168479878881253, 'l2_leaf_reg': 2.463144789589723, 'random_strength': 2.0975260312386657, 'iterations': 300} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
classifier-s2026 B {'train_days': [0, 1], 'validation_day': 3} 1.0 model_seed=2026 cat_multi 239 features {'depth': 7, 'learning_rate': 0.04168479878881253, 'l2_leaf_reg': 2.463144789589723, 'random_strength': 2.0975260312386657, 'iterations': 600} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
yeti-s123 A {'train_days': [0], 'validation_day': 2} 1.0 model_seed=123 cat_yeti 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
yeti-s123 B {'train_days': [0, 1], 'validation_day': 3} 1.0 model_seed=123 cat_yeti 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
yeti-s2026 A {'train_days': [0], 'validation_day': 2} 1.0 model_seed=2026 cat_yeti 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
yeti-s2026 B {'train_days': [0, 1], 'validation_day': 3} 1.0 model_seed=2026 cat_yeti 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
Planned: 8
## screening
qsm-raw A {'train_days': [0], 'validation_day': 2} 0.3 model_seed=42 qsm-raw 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
qsm-raw B {'train_days': [0, 1], 'validation_day': 3} 0.3 model_seed=42 qsm-raw 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
qsm-idcg A {'train_days': [0], 'validation_day': 2} 0.3 model_seed=42 qsm-idcg 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
qsm-idcg B {'train_days': [0, 1], 'validation_day': 3} 0.3 model_seed=42 qsm-idcg 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
pairlogit A {'train_days': [0], 'validation_day': 2} 0.3 model_seed=42 pairlogit 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
pairlogit B {'train_days': [0, 1], 'validation_day': 3} 0.3 model_seed=42 pairlogit 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
Planned: 6
## promotion (example)
qsm-idcg A {'train_days': [0], 'validation_day': 2} 0.5 model_seed=42 qsm-idcg 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
qsm-idcg B {'train_days': [0, 1], 'validation_day': 3} 0.5 model_seed=42 qsm-idcg 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
pairlogit A {'train_days': [0], 'validation_day': 2} 0.5 model_seed=42 pairlogit 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
pairlogit B {'train_days': [0, 1], 'validation_day': 3} 0.5 model_seed=42 pairlogit 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
Planned: 4
## confirm (example)
qsm-idcg A {'train_days': [0], 'validation_day': 2} 1.0 model_seed=42 qsm-idcg 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
qsm-idcg B {'train_days': [0, 1], 'validation_day': 3} 1.0 model_seed=42 qsm-idcg 158 features {'depth': 6, 'learning_rate': 0.1946001132176902, 'l2_leaf_reg': 5.2090024167387865, 'random_strength': 2.9013957465193734, 'iterations': 240} {'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}
Planned: 2
```
