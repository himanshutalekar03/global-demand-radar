import time
from pytrends.exceptions import TooManyRequestsError
from pytrends.request import TrendReq
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

pytrends = TrendReq(hl='en-US', tz=360)

groups = {
    "Jobs": ["data scientist jobs","data analyst jobs", "ai jobs", "web developer jobs"],
    "Learning": ["data science course", "ai course", "web dev course"],
    "Tech": ["ai tools", "chatgpt"],
}

def get_trend(keyword, retries=3, delay=10):
    for attempt in range(retries):
        try:
            pytrends.build_payload([keyword], timeframe="today 5-y")
            return pytrends.interest_over_time()[keyword]
        except TooManyRequestsError:
            print(f"429 for '{keyword}', waiting {delay} seconds...")
            time.sleep(delay)
        except Exception as e:
            print(f"Error for {keyword}: {e}")
            return None
    print(f"Skipping {keyword} after retries.")
    return None


data = {}
for cat, words in groups.items():
    for w in words:
        data[w] = get_trend(w)
        time.sleep(8)


df = pd.DataFrame(data)

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(axis=1)   # drop columns that failed completely

def slope_and_status(series):
    # Clean data
    series = series.replace([np.inf, -np.inf], np.nan).dropna()

    # If too little data, skip
    if len(series) < 5:
        return 0, "Not Enough Data"

    x = np.arange(len(series)).reshape(-1,1)
    y = series.values.reshape(-1,1)

    model = LinearRegression().fit(x, y)
    slope = model.coef_[0][0]

    if slope > 0.02:
        return slope, "Rising"
    elif slope < -0.02:
        return slope, "Declining"
    else:
        return slope, "Stable"


trend_info = []
for k in df.columns:
    slope, status = slope_and_status(df[k])
    trend_info.append((k, slope, status))

trend_df = pd.DataFrame(trend_info, columns=["Keyword","Slope","Status"])

colors = trend_df["Status"].map({
    "Rising":"green",
    "Declining":"red",
    "Stable":"gray"
})

plt.figure(figsize=(10,5))
plt.bar(trend_df["Keyword"], trend_df["Slope"], color=colors)
plt.axhline(0, linestyle="--")
plt.title("Rising vs Falling Trends")
plt.xlabel("Keyword")
plt.ylabel("Trend Strength")
plt.xticks(rotation=30)
plt.grid(axis="y", alpha=0.4)

for i,v in enumerate(trend_df["Slope"]):
    plt.text(i, v, f"{v:.2f}", ha="center", va="bottom" if v>0 else "top")

plt.tight_layout()
plt.show()

job = df["data scientist jobs"]
course = df["data science course"]
gap = job - course


gap_smooth = gap.rolling(8).mean()

plt.figure(figsize=(12,6))

plt.fill_between(gap_smooth.index, gap_smooth, 0,
                 where=(gap_smooth>0), color="green", alpha=0.4, label="Job > Courses")

plt.fill_between(gap_smooth.index, gap_smooth, 0,
                 where=(gap_smooth<0), color="red", alpha=0.4, label="Courses > Job")

plt.plot(gap_smooth, color="black", linewidth=2, label="Skill Gap Trend")
plt.axhline(0, linestyle="--")

plt.title("Skill Gap Analysis (Smoothed)")
plt.xlabel("Time")
plt.ylabel("Job Demand - Course Demand")
plt.legend()
plt.grid(alpha=0.4)
plt.tight_layout()
plt.show()

if gap.mean() > 0:
    print("Skill Gap Exists: Job demand > Learning supply")
else:
    print("Learning supply >= Job demand")
    
y = df["ai tools"].values
x = np.arange(len(y)).reshape(-1,1)
model = LinearRegression().fit(x,y)

future_x = np.arange(len(y)+12).reshape(-1,1)
future_y = model.predict(future_x)

plt.figure(figsize=(12,6))
plt.plot(y, label="Actual", linewidth=2)
plt.plot(future_y, linestyle="--", label="Forecast", linewidth=2)
plt.title("Future Demand Forecast: AI Tools")
plt.xlabel("Time")
plt.ylabel("Search Interest")
plt.legend()
plt.grid(alpha=0.4)
plt.tight_layout()
plt.show()

print("\nTrend Summary:")
print(trend_df)

print("\nSkill Gap Mean:", gap.mean())
print("Forecast: AI Tools demand will keep growing")

