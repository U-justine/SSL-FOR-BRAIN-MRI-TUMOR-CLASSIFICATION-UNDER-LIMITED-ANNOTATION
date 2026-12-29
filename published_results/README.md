# Published results

| File or folder | Content |
|---|---|
| [`tables.md`](tables.md) | accuracy, all metrics and linear evaluation (mean of three seeds) |
| [`test_accuracy_all_105_runs.csv`](test_accuracy_all_105_runs.csv) | test accuracy of every single run, from the run logs |
| [`kaggle_first_four_methods.ipynb`](kaggle_first_four_methods.ipynb) | executed notebook with the full log and tables of the first four methods |
| [`kaggle_imagenet_simclr.ipynb`](kaggle_imagenet_simclr.ipynb) | executed notebook with the full log and tables of ImageNet + SimCLR |
| [`predictions/`](predictions/) | saved test predictions of 60 runs |
| [`linear_evaluation/`](linear_evaluation/) | linear evaluation of single seeds |
| [`pretraining_loss/`](pretraining_loss/) | NT-Xent loss of each epoch |
| [`figures/`](figures/) | figures of the report |

**Which predictions are saved?** All 21 runs of ImageNet + SimCLR, and 39 of the 84 runs of the
other four methods. The files of the first complete run were lost when the Kaggle session was
stopped; its log and tables are in the executed notebook. The 39 files come from a second run
that was stopped early. All 39 results are identical to the first run.
