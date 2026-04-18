# Adult Dataset Fairness Analysis

This project analyzes the UCI Adult dataset to explore fairness in predictive modeling. The workflow includes exploratory data analysis (EDA), model training, fairness evaluation, and a simple mitigation technique.

## Steps Implemented

1. **EDA**
   - Counts records by gender, race, and age group
   - Identifies underrepresented groups
   - Visualizes group distributions

2. **Model Training**
   - Trains a logistic regression model to predict income (as a proxy for hiring success)
   - Reports overall accuracy

3. **Fairness Evaluation**
   - Calculates precision and recall for each gender, race, and age group
   - Visualizes fairness metrics before and after mitigation

4. **Mitigation**
   - Applies reweighting to give more influence to underrepresented groups
   - Retrains the model and compares new fairness metrics

5. **Discussion**
   - Discusses the trade-off between accuracy and fairness

## Files

- `exercise.py`: Main analysis script
- `adult.csv`: Dataset file
- `observation.txt`: Summary and interpretation of results
- `*.png`: Visualizations of group distributions and fairness metrics

## How to Run

1. Install dependencies (in your virtual environment):
   ```
   pip install pandas scikit-learn matplotlib seaborn
   ```
2. Run the analysis:
   ```
   python exercise.py
   ```
3. Review the generated PNG plots and the `observation.txt` file for insights.

## Notes

- The analysis demonstrates the importance of measuring and mitigating bias in predictive models.
- For more advanced fairness techniques, consider exploring additional libraries or methods.
