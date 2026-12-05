# Sprint 3 Report (November 12th to December 5th)

## What's New (User Facing)
 * Established a baseline for evaluating speaker identification accuracy
 * Improved dataset quality by identifying and documenting unusable audio recordings
 * Prepared the dataset for training and evaluating speaker segmentation performance
 * Explored the possibility of supporting audio recordings in multiple languages
 * Began preparing a live demonstration to showcase project progress and current capabilities

## Work Summary (Developer Facing)
During this sprint, our team focused on finalizing data preparation, establishing a baseline model, and preparing for fine-tuning. We continued organizing the RTTM files and updating our spreadsheet to document inaccessible and corrupted audio recordings. We established an 80/20 training and testing split and discussed using scikit-learn to separate the data. We also discussed potentially expanding our dataset to include international languages once we have finished working with the English corpora. Our main priorities moving forward are to generate baseline results, fine-tune the model using our prepared dataset, and prepare for our live demonstration and final semester report.

## Unfinished Work
The following issues were not completed during Sprint 2 and have been moved into the appropriate stages of the Kanban board for continued work in Sprint 3:

* PyTorch is in [Ready] and assigned to Marissa and Quan. 

## Completed Issues/User Stories

Here are links to the issues that we completed in this sprint:

Research on BabyHubert Model (https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/11)
Split Data (https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/12)
Batch Inference Script (https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/14)
Metrics (https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/15)
Baseline Results write up (https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/16)
Complete pretraining usage (https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/17)
Complete fine tuning usage (https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/18)


## Incomplete Issues/User Stories

Here are links to issues we worked on but did not complete in this sprint:

* 

## Code Files for Review
Please review the following code files, which were actively developed during this sprint, for quality:

* [finetuning/build_dataset.py](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/6f0ef102b7e8e47365bec5f45e7c31daf739a3b3/finetuning/build_dataset.py)
* [finetuning/evaluate_models.py] (https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/6f0ef102b7e8e47365bec5f45e7c31daf739a3b3/finetuning/evaluate_models.py) 
* [finetuning/finetune_vtc.py] (https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/6f0ef102b7e8e47365bec5f45e7c31daf739a3b3/finetuning/finetune_vtc.py)
* [finetuning/plot_metrics.py] (https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/6f0ef102b7e8e47365bec5f45e7c31daf739a3b3/finetuning/plot_metrics.py)
* [finetuning/run_inference.py] (https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/6f0ef102b7e8e47365bec5f45e7c31daf739a3b3/finetuning/run_inference.py)

## Retrospective Summary
Here's what went well:
* Established an 80/20 training and testing data split
* Continued organizing audio recordings and RTTM annotation files
* Updated documentation of inaccessible and corrupted audio recordings
* Identified a baseline model to evaluate speaker segmentation performance.
* Made progress toward preparing the dataset for model training and fine-tuning

Here's what we'd like to improve:
* Improve time management and task distribution among team members
* Establish a more consistent approach to tracking model performance and results
* Ensure unusable audio recordings are removed before model training

Here are changes we plan to implement in the next sprint:
* Use evaluation results to identify areas for improvement in speaker segmentation accuracy
* Explore expanding the dataset to include international languages once the English corpora are complete
* Continue documenting model performance and progress throughout development
