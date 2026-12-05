# Sprint 3 Report (November 12th to December 5th)

## What's New (User Facing)
 * Measured the accuracy of the pretrained VTC 2.0 model on our test recordings, getting a baseline for evaluating speaker identification accuracy
 * Improved dataset quality by identifying and documenting unusable audio recordings
 * Split the dataset into training, validation, and test sets for fine-tuning and evaluation
 * Explored the possibility of supporting audio recordings in multiple languages
 * Began preparing a live demonstration to showcase project progress and current capabilities

## Work Summary (Developer Facing)
During this sprint, our team finalized data preparation, ran the baseline model, and prepared for fine-tuning. We continued organizing the RTTM files and updating our spreadsheet to document inaccessible and corrupted audio recordings. We split the data 80/10/10 into training, validation, and test sets by hours of audio within each corpus. We then ran the pretrained VTC 2.0 model on all 154 test recordings from seven corpora and scored it with pyannote.metrics. We also discussed expanding the dataset to international languages once the English corpora are finished. Our main priorities moving forward are to fine-tune VTC 2.0 on the shared training split, compare it with the baseline on the same test set, and prepare for the live demonstration and final semester report.

## Unfinished Work
The following issues were not completed during Sprint 3 and have been moved into the appropriate stages of the Kanban board for continued work in Sprint 4:

* Complete fine tuning usage (#18) is In progress. The fine-tuning script works and passed a trial run, but it has not yet been run on the shared training split.

## Completed Issues/User Stories

Here are links to the issues that we completed in this sprint:

* [Research on BabyHuBERT Model](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/11)
* [Split Data](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/12)
* [Batch Inference Script](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/14)
* [Metrics](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/15)
* [Baseline Results write up](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/16)


## Incomplete Issues/User Stories

Here are links to issues we worked on but did not complete in this sprint:

* [Complete fine tuning usage](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/18): code and trial run done, first fine-tuning on the shared split planned for next sprint
* [Complete pretraining usage](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/17): on hold, since we start from the released pretrained VTC 2.0 weights rather than pre-training from scratch

## Code Files for Review
Please review the following code files, which were actively developed during this sprint, for quality:

* [data_preparation/make_splits.py](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/6f0ef102b7e8e47365bec5f45e7c31daf739a3b3/data_preparation/make_splits.py)
* [finetuning/run_inference.py](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/6f0ef102b7e8e47365bec5f45e7c31daf739a3b3/finetuning/run_inference.py)
* [finetuning/evaluate_models.py](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/6f0ef102b7e8e47365bec5f45e7c31daf739a3b3/finetuning/evaluate_models.py)
* [finetuning/plot_metrics.py](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/6f0ef102b7e8e47365bec5f45e7c31daf739a3b3/finetuning/plot_metrics.py)
* [finetuning/finetune_vtc.py](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/6f0ef102b7e8e47365bec5f45e7c31daf739a3b3/finetuning/finetune_vtc.py)


## Retrospective Summary

Here's what went well:
* Created a reproducible 80/10/10 training, validation, and test split by hours
* Ran the baseline VTC 2.0 model on all 154 test recordings and scored it overall and per corpus
* Continued organizing audio recordings and RTTM annotation files
* Updated documentation of inaccessible and corrupted audio recordings
* Made progress toward preparing the dataset for fine-tuning

Here's what we'd like to improve:
* Improve time management and task distribution among team members
* Make sure everyone uses the same shared data split, so results can be compared
* Establish a more consistent approach to tracking model performance and results
* Ensure unusable audio recordings are removed before model training

Here are changes we plan to implement in the next sprint:
* Fine-tune VTC 2.0 on the shared training split and compare it with the baseline on the same 154 test recordings
* Check the transcript coverage of Brent and EllisWeismer, where baseline errors are highest
* Explore expanding the dataset to include international languages once the English corpora are complete
* Continue documenting model performance and progress throughout development
