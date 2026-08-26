# Customer Segmentation & Revenue Analytics Using Machine Learning

## Project Overview

This project analyzes customer purchasing behavior using the Online Retail dataset and applies Machine Learning to identify meaningful customer segments.

The project uses RFM analysis and K-Means clustering to group customers based on:

- Recency
- Frequency
- Monetary Value

The identified customer segments are then analyzed to understand their revenue contribution and generate actionable business recommendations.

---

## Objective

The objective of this project is to:

- Analyze customer transaction data
- Identify different customer purchasing behaviors
- Create RFM features for each customer
- Apply K-Means clustering
- Segment customers into meaningful groups
- Analyze revenue contribution
- Generate business recommendations

---

## Dataset

The project uses the UCI Online Retail dataset.

### Original Dataset

- Total Transactions: 541,909
- Total Columns: 8

### Dataset Columns

| Column | Description |
|---|---|
| InvoiceNo | Transaction invoice number |
| StockCode | Product code |
| Description | Product description |
| Quantity | Number of products purchased |
| InvoiceDate | Date and time of transaction |
| UnitPrice | Price per product |
| CustomerID | Unique customer identifier |
| Country | Customer country |

---

## Data Cleaning

The following cleaning steps were performed:

- Removed transactions with missing Customer IDs
- Removed cancelled orders
- Removed transactions with zero or negative quantity
- Removed transactions with zero or negative unit price
- Created a TotalPrice feature

After cleaning:

- Valid Transactions: 397,884
- Customers Analyzed: 4,338

### TotalPrice Calculation

```python
TotalPrice = Quantity × UnitPrice

# RFM Analysis

Customer behavior was represented using three features:

## Recency

Number of days since the customer's most recent purchase.

Lower recency means the customer purchased more recently.

## Frequency

Number of unique invoices associated with a customer.

Higher frequency means the customer purchases more often.

## Monetary

Total amount spent by the customer.

Higher monetary value means the customer contributes more revenue.

---

# Machine Learning Model

The project uses K-Means Clustering, an unsupervised machine learning algorithm.

Unlike classification or regression, the dataset does not contain predefined customer labels. The model automatically groups customers with similar RFM behavior.

## Machine Learning Pipeline

Transaction Data
        ↓
Data Cleaning
        ↓
RFM Feature Engineering
        ↓
Log Transformation
        ↓
Feature Standardization
        ↓
K-Means Clustering
        ↓
Customer Segmentation
        ↓
Revenue Analysis
        ↓
Business Insights

---

# Selecting the Number of Clusters

The project tested cluster values from 2 to 8 using two evaluation methods.

## Elbow Method

The Elbow Method measures the reduction in within-cluster variance as the number of clusters increases.

## Silhouette Score

The Silhouette Score measures how well customers fit within their assigned cluster compared to other clusters.

| Number of Clusters | Silhouette Score |
|---|---:|
| 2 | 0.4064 |
| 3 | 0.4156 |
| 4 | 0.3805 |
| 5 | 0.3433 |
| 6 | 0.3307 |
| 7 | 0.2998 |
| 8 | 0.3005 |

K = 3 produced the highest Silhouette Score. However, K = 4 was selected as a practical business segmentation choice because it produced four interpretable and actionable customer groups while maintaining reasonable clustering quality.

---

# Customer Segments

## 1. VIP Customers

- Customers: 558
- Average Recency: 19.50 days
- Average Frequency: 16.03 purchases
- Average Monetary Value: 10,007.54
- Total Revenue: 5,584,207.87
- Revenue Contribution: 62.66%

### Business Recommendation

Offer exclusive rewards, personalized experiences, and loyalty benefits to retain the highest-value customers.

---

## 2. Loyal Customers

- Customers: 1,447
- Average Recency: 45.42 days
- Average Frequency: 4.27 purchases
- Average Monetary Value: 1,667.67
- Total Revenue: 2,413,117.99
- Revenue Contribution: 27.08%

### Business Recommendation

Use personalized offers, cross-selling, and upselling strategies to increase customer value and move suitable customers toward VIP status.

---

## 3. Developing Customers

- Customers: 1,392
- Average Recency: 58.14 days
- Average Frequency: 1.52 purchases
- Average Monetary Value: 392.89
- Total Revenue: 546,901.18
- Revenue Contribution: 6.14%

### Business Recommendation

Use targeted promotions and repeat-purchase incentives to encourage these customers to become more frequent buyers.

---

## 4. Low Value Customers

- Customers: 941
- Average Recency: 259.18 days
- Average Frequency: 1.38 purchases
- Average Monetary Value: 390.20
- Total Revenue: 367,180.86
- Revenue Contribution: 4.12%

### Business Recommendation

Use selective re-engagement campaigns and discount offers to reactivate customers with potential.

---

# Key Business Insights

## VIP Customers Drive Most Revenue

Only 558 VIP customers generate approximately 62.66% of total customer revenue.

This shows that retaining a relatively small group of high-value customers can have a major impact on overall business performance.

## Loyal Customers Represent Growth Potential

Loyal Customers contribute approximately 27.08% of total revenue.

Targeted upselling and cross-selling strategies could help convert suitable loyal customers into VIP customers.

## Developing Customers Need Engagement

Developing Customers are relatively recent but purchase infrequently.

Repeat-purchase campaigns may help increase their frequency and customer lifetime value.

## Low Value Customers Are Highly Inactive

Low Value Customers have an average recency of approximately 259 days.

They are the most inactive segment and may require selective re-engagement strategies.

---

# Project Outputs

The project generates:

outputs/
├── business_insights_summary.csv
├── cluster_summary.csv
├── customer_segments.csv
├── customers_by_segment.png
├── elbow_method.png
├── recency_vs_monetary.png
├── revenue_by_segment.png
├── rfm_customer_data.csv
└── silhouette_scores.png

---

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- K-Means Clustering
- RFM Analysis
- Data Analytics

---

# Conclusion

This project demonstrates an end-to-end customer analytics workflow, starting from raw transaction data and ending with machine-learning-based customer segmentation and business recommendations.

The analysis identified four actionable customer segments based on recency, purchase frequency, and spending behavior. The strongest finding was that only 558 VIP customers generated approximately 62.66% of total revenue, highlighting the importance of targeted customer retention and segmentation strategies.

