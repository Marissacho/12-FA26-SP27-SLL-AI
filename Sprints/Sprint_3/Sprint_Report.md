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



## Incomplete Issues/User Stories

Here are links to issues we worked on but did not complete in this sprint:

* [PyTorch](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/issues/6) We prioritized setting up the server and building the data pipeline, which the PyTorch practice experiment depends on, so it was moved to Sprint 3.

## Code Files for Review
Please review the following code files, which were actively developed during this sprint, for quality:

* [talkbank_audio_scrapper.py](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/main/data_preparation/talkbank_audio_scrapper.py)
* [talkbank_transcript_scrapper.py](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/main/data_preparation/talkbank_transcript_scrapper.py)
* [map_cha_to_rttm.py](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/main/data_preparation/cha_to_rttm/map_cha_to_rttm.py)
* [cha_vtc_map_by_file.py](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/main/data_preparation/cha_to_rttm/cha_vtc_map_by_file.py)
* [calculate_audio_hours.py](https://github.com/Marissacho/12-FA26-SP27-SLL-AI/blob/main/data_preparation/calculate_audio_hours.py)

## Retrospective Summary
Here's what went well:
* We obtained server space and every member can work in the same environment.
* The data pipeline now runs from TalkBank download to reference .rttm files.
* Configuration files let us add corpora without changing code.
* We have 3000 hours of data in our server

Here's what we'd like to improve:
* Assign milestones, story points, and assignees to every issue.
* Start PyTorch earlier so it does not block fine-tuning.
* Adjust dataset so that data that could cause problems is removed/watched carefully

Here are changes we plan to implement in the next sprint:
* Identify and implement appropriate evaluation metrics to measure model performance
* Begin training and testing the selected model using the available data
* Use the evaluation results to identify areas for improvement and refine the model that we choose to move forward with

