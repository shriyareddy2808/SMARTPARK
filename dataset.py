import pandas as pd
import random

data = []

days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
locations = ["A","B","C"]
weather_types = ["Sunny","Rainy","Cloudy"]
zone_types = ["Office","Mall","Residential"]

for i in range(1000):  # increased data size
    hour = random.randint(0,23)
    day = random.choice(days)
    location = random.choice(locations)
    weather = random.choice(weather_types)
    zone = random.choice(zone_types)

    is_weekend = 1 if day in ["Sat","Sun"] else 0
    event = random.choice([0,1])

    # traffic logic
    if 8 <= hour <= 10 or 17 <= hour <= 20:
        traffic = "High"
        slots = random.randint(0,3)
    elif 11 <= hour <= 16:
        traffic = "Medium"
        slots = random.randint(2,6)
    else:
        traffic = "Low"
        slots = random.randint(5,10)

    # add noise (realistic behavior)
    slots = max(0, slots + random.randint(-2,2))

    data.append([hour, day, location, traffic, weather, zone, is_weekend, event, slots])

df = pd.DataFrame(data, columns=[
    "hour","day","location","traffic","weather","zone","is_weekend","event","available_slots"
])

df.to_csv("parking_data.csv", index=False)

print("Advanced dataset created!")