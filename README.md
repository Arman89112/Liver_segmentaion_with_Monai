# Liver Segmentation with MONAI & PyTorch (3D UNet)

I built this project to learn 3D liver segmentation using PyTorch and to get hands-on experience with MONAI for the first time. Everything is set up so anyone can follow along, inspect the trained results, or rerun the full workflow on Kaggle.

I am also uploading the Kaggle notebook alongside this repository so you can see the exact cells I ran step by step and reproduce the run on your own Kaggle account.

## Training Summary
- **Epochs:** 150
- **Best Test Dice:** 0.8614 (Epoch 149)
- **Final Train Loss / Dice:** 0.0560 / 0.9440
- **Final Test Loss / Dice:** 0.1459 / 0.8541

## Quick Inference (No Retraining Required)
Clone this repository and open `testing.ipynb`. It loads the saved checkpoint (`results/best_metric_model.pth`), training logs (`results/*.npy`), and sample test volume (`results/sample_case.pt`) directly so you can plot the curves and inspect a prediction right away.

## How to Rerun on Kaggle
1. Attach the two raw Kaggle datasets: `andrewmvd/liver-tumor-segmentation` and `andrewmvd/liver-tumor-segmentation-part-2`.
2. Clone this repository in a **CPU** Kaggle session and run `python -u preporcess.py` once to save lightweight `.pt` volumes into `/kaggle/working/preprocessed_lits`. Save that notebook output so you do not have to repeat preprocessing.
3. Switch the accelerator to **GPU**, attach the saved preprocessed output, and run `python -u train.py` to train the 3D UNet and write metrics and checkpoints to `/kaggle/working/liver_run/results`.
4. Run `testing.ipynb` (or follow the uploaded Kaggle notebook) to generate the loss/Dice plots and slice predictions.

## Loss and Dice Curves
![Training Curves](results/training_curves.png)

## Sample Held-Out Prediction
![Sample Prediction](results/sample_prediction.png)
