## Feature availability and leakage register

The ETA is estimated at order confirmation. Only information available at that point is eligible as a predictor.

| Column | ETA decision | Reason |
|---|---|---|
| order_id | Exclude | Unique transaction identifier |
| customer_id | Exclude | Identifier; not a generalisable operational predictor |
| restaurant_id | Transform | Use training-only frequency encoding; restaurant attributes joined separately |
| order_ts | Transform | Extract hour, peak-hour flag and cyclical hour features |
| city | Keep | Available at order confirmation |
| items | Keep | Known when order is placed |
| order_value_inr | Keep | Known from order details |
| distance_km | Keep | Delivery distance; impute missing values in pipeline |
| prep_time_min | Exclude | Actual kitchen preparation time is not reliably known at order confirmation |
| rider_load | Exclude | Rider may not yet be assigned |
| weather | Keep | Weather information; impute missing values in pipeline |
| payment_mode | Keep | Selected payment mode |
| promo_used | Keep | Promotion status |
| delivery_time_min | Target | Value being predicted; never a predictor |
| cancelled | Exclude | Outcome not known at estimate time |
| refund_issued | Exclude | Post-order outcome |

### Additional restaurant attributes

The following attributes are joined from `restaurants.csv` using `restaurant_id`:

| Feature | Decision | Reason |
|---|---|---|
| cuisine | Keep | Restaurant cuisine is available from reference data |
| rating | Keep | Restaurant rating is available from reference data |
| avg_prep_min | Keep | Historical restaurant preparation-time average, not actual preparation time for the current order |
| price_tier | Keep | Restaurant pricing category is available from reference data |

The `is_value_outlier` feature is derived using training-set IQR fences and retained as a predictor. The flag is available at prediction time because it depends only on order value.
