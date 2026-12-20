# AI Smart Agriculture System (ML Project)

## 1. Machine Learning Basics

- **Machine Learning (ML):** Teaching computers to learn from data without explicitly writing rules for every task.
- **Feature:** Input values such as Nitrogen (N), Phosphorus (P), Potassium (K), etc.
- **Target:** The output or answer, such as the crop name.
- **Classification:** Identifying categories or types (Module 1 and Module 2).
- **Regression:** Predicting numerical values (Module 3).
- **Training Data:** Data used to teach the model.
- **Testing Data:** Data used to evaluate the model's performance.
- **Random Forest:** An algorithm that combines multiple Decision Trees and uses voting or averaging to make predictions.
- **CNN:** A neural network that identifies patterns, shapes, and spots in images.
- **Transfer Learning:** Using a previously trained model for a new task.

**Machine Learning Workflow:**

Data → Cleaning → Splitting → Training → Testing → Saving → Application

## 2. Project Setup

1. Install Python 3.11 and Visual Studio Code (VS Code).
2. Open the project folder and start the terminal.
3. Create a virtual environment:

   ```bash
   python -m venv venv
   ```

4. Activate the virtual environment:

   ```bash
   venv\Scripts\activate
   ```

   For Mac/Linux:

   ```bash
   source venv/bin/activate
   ```

5. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

## 3. Dataset Collection (From Kaggle)

Download the following datasets from Kaggle:

- **Crop Recommendation Dataset:** Save it as `data/Crop_recommendation.csv`.
- **Crop Production in India:** Save it as `data/crop_production.csv`.
- **PlantVillage Dataset:** Save the images inside `data/PlantVillage/` with their respective class folders.

## 4. Model Training and Application Running

Run the following commands in the VS Code terminal:

```bash
python train_crop.py
python train_yield.py
python train_disease.py
streamlit run app.py
```

**Note:** Disease detection training may take a long time on a CPU. It is recommended to use Google Colab with GPU support.

After training in Google Colab, place `disease.keras` and `classes.json` inside your project's `models` folder.

## 5. Viva Questions and Answers

**Q1. Why did you use Random Forest?**

Random Forest reduces overfitting and performs well on structured or tabular data.

**Q2. What is MAE?**

MAE stands for Mean Absolute Error. It measures the average difference between actual and predicted values.

**Q3. What is R² Score?**

R² Score measures how well the model explains the variation in the data. A score closer to 1 indicates a better fit.

**Q4. Why did you use MobileNetV2?**

MobileNetV2 is lightweight, fast, and suitable for image classification tasks.

**Q5. What are the limitations of this project?**

The model may have lower accuracy on real farm images. It can also fail to identify diseases that are not included in its training dataset.