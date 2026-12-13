# EXP-ENS-03 — агрегированные результаты

Настройка всех ансамблей — RRF k=10, веса по 0.5. Окно control соответствует дню 4.
SHA-256 полного машинного отчёта — `b75216c6aa4391b264f9444ab86d2deb79587cd8d16fe2770e321704d1c4ba66`.

## NDCG и paired bootstrap

| Ансамбль | Фолд | Выдачи | Контактные | NDCG@10 | Contact | No-contact | Δ | 95% интервал |
|---|---|---:|---:|---:|---:|---:|---:|---|
| cpu-pairs | A | 5958 | 284 | 0.305060253 | 0.387323842 | 0.300942724 | +0.000000000 | [+0.000000000, +0.000000000] |
| cpu-pairs | B | 5938 | 241 | 0.295074431 | 0.369658725 | 0.291919295 | +0.000000000 | [+0.000000000, +0.000000000] |
| cpu-pairs | A+B | 11896 | 525 | 0.300075736 | 0.379214712 | 0.296421883 | +0.000000000 | [+0.000000000, +0.000000000] |
| cpu-pairs | control | 6397 | 281 | 0.299335123 | 0.347318930 | 0.297130504 | +0.000000000 | [+0.000000000, +0.000000000] |
| gpu-best-best | A | 5958 | 284 | 0.304775674 | 0.381165635 | 0.300952138 | -0.000284578 | [-0.002696393, +0.002081720] |
| gpu-best-best | B | 5938 | 241 | 0.296302796 | 0.363677654 | 0.293452640 | +0.001228365 | [-0.000910164, +0.003421888] |
| gpu-best-best | A+B | 11896 | 525 | 0.300546358 | 0.373137819 | 0.297194804 | +0.000470621 | [-0.001140396, +0.002130289] |
| gpu-best-best | control | 6397 | 281 | 0.299811393 | 0.341546903 | 0.297893852 | +0.000476270 | [-0.001664767, +0.002543177] |
| cpu-classifier-gpu-yeti | A | 5958 | 284 | 0.303564132 | 0.383490946 | 0.299563565 | -0.001496121 | [-0.003433410, +0.000337821] |
| cpu-classifier-gpu-yeti | B | 5938 | 241 | 0.294665339 | 0.365076900 | 0.291686721 | -0.000409092 | [-0.002126873, +0.001252236] |
| cpu-classifier-gpu-yeti | A+B | 11896 | 525 | 0.299122216 | 0.375038022 | 0.295617177 | -0.000953520 | [-0.002192135, +0.000344293] |
| cpu-classifier-gpu-yeti | control | 6397 | 281 | 0.300280816 | 0.342537928 | 0.298339310 | +0.000945693 | [-0.000712820, +0.002526004] |
| gpu-classifier-cpu-yeti | A | 5958 | 284 | 0.303700104 | 0.384422718 | 0.299659706 | -0.001360148 | [-0.003180988, +0.000433127] |
| gpu-classifier-cpu-yeti | B | 5938 | 241 | 0.295634931 | 0.368496560 | 0.292552668 | +0.000560499 | [-0.001295989, +0.002371916] |
| gpu-classifier-cpu-yeti | A+B | 11896 | 525 | 0.299674297 | 0.377111853 | 0.296098999 | -0.000401439 | [-0.001714743, +0.000893177] |
| gpu-classifier-cpu-yeti | control | 6397 | 281 | 0.299774264 | 0.343855031 | 0.297748970 | +0.000439141 | [-0.001251427, +0.002135234] |

## Diversity

| Фолд | Тип | Первая модель | Вторая модель | Spearman | Jaccard@10 | Pearson NDCG |
|---|---|---|---|---:|---:|---:|
| A | components | cpu-classifier | gpu-classifier | 0.961604 | 0.854342 | 0.947442 |
| A | components | cpu-classifier | cpu-yeti | 0.918721 | 0.771749 | 0.901053 |
| A | components | cpu-classifier | gpu-yeti | 0.937390 | 0.803035 | 0.926780 |
| A | components | gpu-classifier | cpu-yeti | 0.922956 | 0.780006 | 0.903394 |
| A | components | gpu-classifier | gpu-yeti | 0.940873 | 0.810147 | 0.930417 |
| A | components | cpu-yeti | gpu-yeti | 0.958600 | 0.837400 | 0.931208 |
| A | ensembles | cpu-pairs | gpu-best-best | 0.974421 | 0.873617 | 0.950303 |
| A | ensembles | cpu-pairs | cpu-classifier-gpu-yeti | 0.985385 | 0.904619 | 0.968170 |
| A | ensembles | cpu-pairs | gpu-classifier-cpu-yeti | 0.985532 | 0.911144 | 0.972306 |
| A | ensembles | gpu-best-best | cpu-classifier-gpu-yeti | 0.986274 | 0.911532 | 0.970277 |
| A | ensembles | gpu-best-best | gpu-classifier-cpu-yeti | 0.985299 | 0.903746 | 0.966338 |
| A | ensembles | cpu-classifier-gpu-yeti | gpu-classifier-cpu-yeti | 0.974064 | 0.870317 | 0.953096 |
| B | components | cpu-classifier | gpu-classifier | 0.960211 | 0.837303 | 0.944995 |
| B | components | cpu-classifier | cpu-yeti | 0.925805 | 0.774520 | 0.908912 |
| B | components | cpu-classifier | gpu-yeti | 0.939356 | 0.795004 | 0.922346 |
| B | components | gpu-classifier | cpu-yeti | 0.929295 | 0.778372 | 0.916360 |
| B | components | gpu-classifier | gpu-yeti | 0.943573 | 0.800612 | 0.927043 |
| B | components | cpu-yeti | gpu-yeti | 0.971232 | 0.864689 | 0.953064 |
| B | ensembles | cpu-pairs | gpu-best-best | 0.976930 | 0.873388 | 0.956990 |
| B | ensembles | cpu-pairs | cpu-classifier-gpu-yeti | 0.988619 | 0.917450 | 0.974198 |
| B | ensembles | cpu-pairs | gpu-classifier-cpu-yeti | 0.985133 | 0.901157 | 0.970475 |
| B | ensembles | gpu-best-best | cpu-classifier-gpu-yeti | 0.985715 | 0.901774 | 0.971083 |
| B | ensembles | gpu-best-best | gpu-classifier-cpu-yeti | 0.988929 | 0.917344 | 0.972630 |
| B | ensembles | cpu-classifier-gpu-yeti | gpu-classifier-cpu-yeti | 0.977138 | 0.873417 | 0.956440 |
| control | components | cpu-classifier | gpu-classifier | 0.966385 | 0.845272 | 0.953573 |
| control | components | cpu-classifier | cpu-yeti | 0.937199 | 0.787981 | 0.920350 |
| control | components | cpu-classifier | gpu-yeti | 0.944586 | 0.798079 | 0.928391 |
| control | components | gpu-classifier | cpu-yeti | 0.938489 | 0.786778 | 0.922108 |
| control | components | gpu-classifier | gpu-yeti | 0.947418 | 0.802764 | 0.932833 |
| control | components | cpu-yeti | gpu-yeti | 0.975573 | 0.875322 | 0.957701 |
| control | ensembles | cpu-pairs | gpu-best-best | 0.980110 | 0.878867 | 0.960934 |
| control | ensembles | cpu-pairs | cpu-classifier-gpu-yeti | 0.990416 | 0.922882 | 0.976196 |
| control | ensembles | cpu-pairs | gpu-classifier-cpu-yeti | 0.987468 | 0.906090 | 0.973723 |
| control | ensembles | gpu-best-best | cpu-classifier-gpu-yeti | 0.987653 | 0.907345 | 0.975480 |
| control | ensembles | gpu-best-best | gpu-classifier-cpu-yeti | 0.990334 | 0.922624 | 0.976546 |
| control | ensembles | cpu-classifier-gpu-yeti | gpu-classifier-cpu-yeti | 0.981068 | 0.884233 | 0.962761 |
| A+B | components | cpu-classifier | gpu-classifier | 0.960908 | 0.845834 | 0.946250 |
| A+B | components | cpu-classifier | cpu-yeti | 0.922258 | 0.773133 | 0.904950 |
| A+B | components | cpu-classifier | gpu-yeti | 0.938372 | 0.799025 | 0.924604 |
| A+B | components | gpu-classifier | cpu-yeti | 0.926122 | 0.779190 | 0.909822 |
| A+B | components | gpu-classifier | gpu-yeti | 0.942221 | 0.805386 | 0.928760 |
| A+B | components | cpu-yeti | gpu-yeti | 0.964908 | 0.851026 | 0.942001 |
| A+B | ensembles | cpu-pairs | gpu-best-best | 0.975674 | 0.873503 | 0.953609 |
| A+B | ensembles | cpu-pairs | cpu-classifier-gpu-yeti | 0.987000 | 0.911026 | 0.971153 |
| A+B | ensembles | cpu-pairs | gpu-classifier-cpu-yeti | 0.985333 | 0.906157 | 0.971396 |
| A+B | ensembles | gpu-best-best | cpu-classifier-gpu-yeti | 0.985995 | 0.906660 | 0.970680 |
| A+B | ensembles | gpu-best-best | gpu-classifier-cpu-yeti | 0.987113 | 0.910536 | 0.969451 |
| A+B | ensembles | cpu-classifier-gpu-yeti | gpu-classifier-cpu-yeti | 0.975600 | 0.871865 | 0.954759 |

## Проверка происхождения

Для A/B и исторического CPU-контроля SHA-256 сверены с сохранёнными артефактами. Для GPU-контроля зафиксированы SHA-256 текущих файлов после сверки их оценок по выдачам с сохранёнными оценками и метаданными.

```json
{
  "trial_lineage": {
    "cat-classifier": {
      "screening": {
        "study": "exp-gpu-01:cat_multi:screening",
        "trial": 12,
        "mlflow_run": "5e2b8f29553a46c1aabe1c9d94a08918"
      },
      "promotion": {
        "study": "exp-gpu-01:cat_multi:promotion",
        "trial": 5,
        "mlflow_run": "84633634457b4350a81b6191ea3279bf"
      },
      "confirm": {
        "study": "exp-gpu-01:cat_multi:confirm",
        "trial": 1,
        "mlflow_run": "200ecf967a2b4dbab6b7ba80e0d3791e"
      },
      "control": {
        "confirm_trial": 1,
        "mlflow_run": "6cb54874a9e14c0095e6ee3611957881"
      }
    },
    "yeti": {
      "screening": {
        "study": "exp-gpu-01:cat_yeti:screening",
        "trial": 5,
        "mlflow_run": "ad6f650963014084a7cd7775d85f92d8"
      },
      "promotion": {
        "study": "exp-gpu-01:cat_yeti:promotion",
        "trial": 3,
        "mlflow_run": "2af3367a6d49422ba2b61c7574e23197"
      },
      "confirm": {
        "study": "exp-gpu-01:cat_yeti:confirm",
        "trial": 2,
        "mlflow_run": "1d611f0ab2b640d2b6481a19238bb091"
      },
      "control": {
        "confirm_trial": 2,
        "mlflow_run": "4d872f4ffb2b47e198aa4d54803daed5"
      }
    }
  },
  "folds": {
    "A": {
      "cpu-classifier": {
        "run_id": "6b35afd81f8d4610bf90e7ee469b4833",
        "prediction_sha256": "1573638efa5f0fa700dd653df9da315c56d7226d12c150ff6c8efcf26450e607",
        "prediction_checksum": "archived-ensemble",
        "runner_result_sha256": "529007d84a54e505802031922f7d489ce486340579f1db7f06959172c0d5b6c1",
        "train": {
          "days": [
            0
          ],
          "rows": 696351,
          "searches": 20258,
          "search_sha256": "dd8ebb9c25e9ab925f581548afdffbf4d8d515f02bc9e3540e344290249b5e85"
        },
        "parameters": {
          "iterations": 200
        },
        "feature_order_sha256": "c52535cffc07ce58db3251114ab9693fe0452f7fa70c7ea972b2450bd9001e0e"
      },
      "gpu-classifier": {
        "run_id": "b3c3ec5a8f034018b5f7c55c9ed1eee1",
        "prediction_sha256": "eec08326f7ad00f053c58b53c39fc541bf42fcd0a185c86e3918061416488eff",
        "prediction_checksum": "archived-ensemble",
        "runner_result_sha256": "d28c19e81e8d73ba62d9d99ff866dd56e46ae55762007c6bd3e7cf1e6f40f25f",
        "train": {
          "days": [
            0
          ],
          "rows": 696351,
          "searches": 20258,
          "search_sha256": "dd8ebb9c25e9ab925f581548afdffbf4d8d515f02bc9e3540e344290249b5e85"
        },
        "parameters": {
          "iterations": 300,
          "depth": 7,
          "learning_rate": 0.04168479878881253,
          "l2_leaf_reg": 2.463144789589723,
          "random_strength": 2.0975260312386657
        },
        "feature_order_sha256": "c52535cffc07ce58db3251114ab9693fe0452f7fa70c7ea972b2450bd9001e0e"
      },
      "cpu-yeti": {
        "run_id": "f9eebcc1129446af8f0bc5506b9e75fb",
        "prediction_sha256": "a395ecf6a07cae2da1a3c600d9522f011abce9894eaa9a9f2f0d2d7d4518bfdb",
        "prediction_checksum": "archived-ensemble",
        "runner_result_sha256": "035be6bdbbead829207bc3cc6660a4d85c57a53494790a30a975637d99a4e6eb",
        "train": {
          "days": [
            0
          ],
          "rows": 696351,
          "searches": 20258,
          "search_sha256": "dd8ebb9c25e9ab925f581548afdffbf4d8d515f02bc9e3540e344290249b5e85"
        },
        "parameters": {
          "iterations": 80
        },
        "feature_order_sha256": "63d1ef80da47c80dd9409c1f857e1fd1e5c5ac26b4e9ae0650c89f22d6ca95c9"
      },
      "gpu-yeti": {
        "run_id": "db2701e948924c5aa341de15b13ce76b",
        "prediction_sha256": "0c60b82822631e84ce0e284121cf3a9783678bc252de00eb7730a3084587ce17",
        "prediction_checksum": "archived-ensemble",
        "runner_result_sha256": "63e43d7be2ad0c1149a6dee9c53020a790cbc7e8b600ec5edbf7494e0378b8bb",
        "train": {
          "days": [
            0
          ],
          "rows": 696351,
          "searches": 20258,
          "search_sha256": "dd8ebb9c25e9ab925f581548afdffbf4d8d515f02bc9e3540e344290249b5e85"
        },
        "parameters": {
          "iterations": 240,
          "depth": 6,
          "learning_rate": 0.1946001132176902,
          "l2_leaf_reg": 5.2090024167387865,
          "random_strength": 2.9013957465193734
        },
        "feature_order_sha256": "63d1ef80da47c80dd9409c1f857e1fd1e5c5ac26b4e9ae0650c89f22d6ca95c9"
      }
    },
    "B": {
      "cpu-classifier": {
        "run_id": "083023d0a39f47dea3f63946261b28b9",
        "prediction_sha256": "83aa06e9d9ca6fe2470806a7b09143eb4d35709d61ef7a2a0c8412cfb8bd9d1c",
        "prediction_checksum": "archived-ensemble",
        "runner_result_sha256": "5d73be0635ed139621e4a543329103fcbf367c72aa7a9cd9c0923fd6fed784ad",
        "train": {
          "days": [
            0,
            1
          ],
          "rows": 1346832,
          "searches": 39306,
          "search_sha256": "6d8dcccc33995775b8fe942b017063b919d4a852e50d6c44b9316543a3e37b2f"
        },
        "parameters": {
          "iterations": 400
        },
        "feature_order_sha256": "c52535cffc07ce58db3251114ab9693fe0452f7fa70c7ea972b2450bd9001e0e"
      },
      "gpu-classifier": {
        "run_id": "420f30b52cca44af967d5235b1c4d0c3",
        "prediction_sha256": "5689e71d4d75d9be7bdf59e1e912a0b72b51afb59ae8968652a63b2b441b5e29",
        "prediction_checksum": "archived-ensemble",
        "runner_result_sha256": "aa13d1693c2fde888e821e5ceb26162e48aa355b87fd4776309d26a22436d115",
        "train": {
          "days": [
            0,
            1
          ],
          "rows": 1346832,
          "searches": 39306,
          "search_sha256": "6d8dcccc33995775b8fe942b017063b919d4a852e50d6c44b9316543a3e37b2f"
        },
        "parameters": {
          "iterations": 600,
          "depth": 7,
          "learning_rate": 0.04168479878881253,
          "l2_leaf_reg": 2.463144789589723,
          "random_strength": 2.0975260312386657
        },
        "feature_order_sha256": "c52535cffc07ce58db3251114ab9693fe0452f7fa70c7ea972b2450bd9001e0e"
      },
      "cpu-yeti": {
        "run_id": "f3fb5be0284c4080b64ef756341c96be",
        "prediction_sha256": "b82fa0355000374cf3164e827c138960e2b86866bce99a775c4acf2a4f7a7842",
        "prediction_checksum": "archived-ensemble",
        "runner_result_sha256": "23cd016c67b500f1a6f07062ca1dbb271a674dcec17674f6936d2989ff05b9c3",
        "train": {
          "days": [
            0,
            1
          ],
          "rows": 1346832,
          "searches": 39306,
          "search_sha256": "6d8dcccc33995775b8fe942b017063b919d4a852e50d6c44b9316543a3e37b2f"
        },
        "parameters": {
          "iterations": 80
        },
        "feature_order_sha256": "63d1ef80da47c80dd9409c1f857e1fd1e5c5ac26b4e9ae0650c89f22d6ca95c9"
      },
      "gpu-yeti": {
        "run_id": "f2bb3c3635264a6fbf3a9c22ac5664bd",
        "prediction_sha256": "67604871fd30a9472e7630fc8324e20ee698eff968f01bf682eb805b3154fded",
        "prediction_checksum": "archived-ensemble",
        "runner_result_sha256": "9fa85f99e3d59a0dddcf07c4e42d622ca6f692122ad53d44648156e3772295f6",
        "train": {
          "days": [
            0,
            1
          ],
          "rows": 1346832,
          "searches": 39306,
          "search_sha256": "6d8dcccc33995775b8fe942b017063b919d4a852e50d6c44b9316543a3e37b2f"
        },
        "parameters": {
          "iterations": 240,
          "depth": 6,
          "learning_rate": 0.1946001132176902,
          "l2_leaf_reg": 5.2090024167387865,
          "random_strength": 2.9013957465193734
        },
        "feature_order_sha256": "63d1ef80da47c80dd9409c1f857e1fd1e5c5ac26b4e9ae0650c89f22d6ca95c9"
      }
    },
    "control": {
      "cpu-classifier": {
        "prediction_sha256": "ce6c6fed360a40c3c23c3795d05cbb14132ec37cc8633a16195bc10720f96829",
        "model_sha256": "384baf8094b16fcbc0fdba5186499e9b04ac192f0b4a90f005d48ead1c88e216",
        "prediction_checksum": "historical-model-and-verified-release",
        "selected_train_rows_sha256": "aa31898d12fa2c1b4825ab05ae4021ba0d629c21a96133aa4229f1371a72966e",
        "train_rows": 1965827,
        "feature_order_sha256": "c52535cffc07ce58db3251114ab9693fe0452f7fa70c7ea972b2450bd9001e0e",
        "git_commit": "4c0e13a416e2bbed2fbddffdb83210b607301608"
      },
      "gpu-classifier": {
        "run_id": "1cda5b01e8354593ba6b36eeb3131e46",
        "prediction_sha256": "acf7db8bea05414ab7c3afb1547f7b1608b415c9d171c90d3a3559f124cb6b18",
        "prediction_checksum": "new-snapshot",
        "runner_result_sha256": "fcf77ac4b02a1f222f927b9e25e78ec85595bdd7ef97de39776eae914ebd4b47",
        "train": {
          "days": [
            0,
            1,
            2
          ],
          "rows": 1965827,
          "searches": 57655,
          "search_sha256": "50e1c53697e3a1b38f60554b23ecb87f355ad5942b1da85d5439986169bcf55a"
        },
        "parameters": {
          "iterations": 600,
          "depth": 7,
          "learning_rate": 0.04168479878881253,
          "l2_leaf_reg": 2.463144789589723,
          "random_strength": 2.0975260312386657
        },
        "feature_order_sha256": "c52535cffc07ce58db3251114ab9693fe0452f7fa70c7ea972b2450bd9001e0e"
      },
      "cpu-yeti": {
        "prediction_sha256": "f9921dc2656bc334507d8b112968f5b965ef0c900dd4fd3a408d287c6394bbc5",
        "model_sha256": "30aa480b63fcee279cccb2d13e7ff9bd44503b109a21296c9709a4b2d1691f71",
        "prediction_checksum": "historical-model-and-verified-release",
        "selected_train_rows_sha256": "aa31898d12fa2c1b4825ab05ae4021ba0d629c21a96133aa4229f1371a72966e",
        "train_rows": 1965827,
        "feature_order_sha256": "63d1ef80da47c80dd9409c1f857e1fd1e5c5ac26b4e9ae0650c89f22d6ca95c9",
        "git_commit": "4c0e13a416e2bbed2fbddffdb83210b607301608"
      },
      "gpu-yeti": {
        "run_id": "890effba998742e7a9f7746f8bf9a9bd",
        "prediction_sha256": "445824093fbeb8e2007b7a762bcd3e6e5e8c4e8b68c8a27485f27a68d693cd4a",
        "prediction_checksum": "new-snapshot",
        "runner_result_sha256": "75beb5d326a7f89d2b40e6cba9c1beba4ec9ada150e1d22b7cb9a20f0d2271c8",
        "train": {
          "days": [
            0,
            1,
            2
          ],
          "rows": 1965827,
          "searches": 57655,
          "search_sha256": "50e1c53697e3a1b38f60554b23ecb87f355ad5942b1da85d5439986169bcf55a"
        },
        "parameters": {
          "iterations": 240,
          "depth": 6,
          "learning_rate": 0.1946001132176902,
          "l2_leaf_reg": 5.2090024167387865,
          "random_strength": 2.9013957465193734
        },
        "feature_order_sha256": "63d1ef80da47c80dd9409c1f857e1fd1e5c5ac26b4e9ae0650c89f22d6ca95c9"
      }
    }
  },
  "published_ensemble_sha256": {
    "cpu": "7e6b0c982d2350085483009fe9dc7fc1a4598600f42c805369243a5b36d2d6b3",
    "gpu": "ebc9a21937703356a75f4e6c4f498262f0be6d5f7be8eebad52cd78057ddc3d6"
  }
}
```
