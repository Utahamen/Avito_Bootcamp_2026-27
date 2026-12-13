# Dry-run EXP-LTR-03

```text
## Screening
{'model': 'residual', 'fold': 'A', 'fraction': 0.3, 'variant': 1, 'parameters': {'iterations': 400, 'depth': 7, 'learning_rate': 0.05, 'l2_leaf_reg': 3.0, 'random_strength': 1.0, 'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}} {'train_days': [0], 'validation_day': 2} 239 features
{'model': 'residual', 'fold': 'B', 'fraction': 0.3, 'variant': 1, 'parameters': {'iterations': 400, 'depth': 7, 'learning_rate': 0.05, 'l2_leaf_reg': 3.0, 'random_strength': 1.0, 'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': 0.7}} {'train_days': [0, 1], 'validation_day': 3} 239 features
{'model': 'ranknet', 'fold': 'A', 'fraction': 0.3, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0], 'validation_day': 2} 239 features
{'model': 'ranknet', 'fold': 'B', 'fraction': 0.3, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0, 1], 'validation_day': 3} 239 features
{'model': 'lambdarank', 'fold': 'A', 'fraction': 0.3, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0], 'validation_day': 2} 239 features
{'model': 'lambdarank', 'fold': 'B', 'fraction': 0.3, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0, 1], 'validation_day': 3} 239 features
{'model': 'listnet', 'fold': 'A', 'fraction': 0.3, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0], 'validation_day': 2} 239 features
{'model': 'listnet', 'fold': 'B', 'fraction': 0.3, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0, 1], 'validation_day': 3} 239 features
Planned: 8
## Promotion (example)
{'model': 'lambdarank', 'fold': 'A', 'fraction': 0.5, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0], 'validation_day': 2} 239 features
{'model': 'lambdarank', 'fold': 'B', 'fraction': 0.5, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0, 1], 'validation_day': 3} 239 features
{'model': 'listnet', 'fold': 'A', 'fraction': 0.5, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0], 'validation_day': 2} 239 features
{'model': 'listnet', 'fold': 'B', 'fraction': 0.5, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0, 1], 'validation_day': 3} 239 features
Planned: 4
## Confirm (example)
{'model': 'lambdarank', 'fold': 'A', 'fraction': 1.0, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0], 'validation_day': 2} 239 features
{'model': 'lambdarank', 'fold': 'B', 'fraction': 1.0, 'variant': 1, 'parameters': {'epochs': 5, 'learning_rate': 0.001, 'batch_rows': 4096, 'batch_searches': 96, 'max_pairs': 1024}} {'train_days': [0, 1], 'validation_day': 3} 239 features
Planned: 2
```
