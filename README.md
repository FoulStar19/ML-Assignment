# ML-Assignment

Assignment Title:
Smart Retail Sales Prediction and Optimization System Using Machine Learning

## Assumptions and limitations

- **Same-day inputs.** The model predicts the Units_Sold of one record (store, product, day) from that day's own conditions:
  price, discount, promotion, holiday, month, marketing spend, customer footfall, weather, store type and product category.
  It uses no earlier sales (no lag features). Customer footfall and marketing spend are only known on the day itself, so to predict
  a future day they must be planned or estimated (the dashboard starts from typical values).
- **Time-based evaluation.** The latest 30% of dates are held out as the test set. Cleaning statistics, scaling and encoding use the
  training period only, and tuning uses time-ordered cross-validation on the training data. The league table is ranked on the test set;
  the training log also states whether the winner has the lowest cross-validation RMSE.
- **Day-by-day stock plan.** The replenishment plan predicts every future day separately with the same-day model. Footfall and marketing spend
  follow the typical pattern for each day of the year, and the Holiday flag is a probability mix, because none of them is known in advance;
  price, discount, promotion, weather and competitor price stay as entered. Treat the order date as an estimate (the dashboard shows a range).
- **Data.** The dataset looks synthetic (for example, the Holiday flag differs between records of the same date), so real-world
  accuracy may differ.