from operator import index
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import glob
import os

data_dir = "202507-citibike-tripdata"
csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))

dfs = []
for file in csv_files:
    df = pd.read_csv(file, low_memory=False)
    dfs.append(df)

df = pd.concat(dfs, ignore_index=True)

df['started_at'] = pd.to_datetime(df['started_at'])
df['ended_at'] = pd.to_datetime(df['ended_at'])
df['duration_minutes'] = (df['ended_at'] - df['started_at']).dt.total_seconds() / 60

# Clean the data
initial_count = len(df)
df_clean = df[(df['duration_minutes'] > 0) & (df['duration_minutes'] <= 180)].copy()

#Warm-up Questions
# Question 1
plt.figure(figsize=(12, 6))
plt.hist(df_clean['duration_minutes'], bins=100, edgecolor='black', alpha=0.7)
plt.xlabel('Ride Duration (minutes)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Histogram of Ride Durations', fontsize=14, fontweight='bold')
plt.xlim(0, 60) 
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('ride_duration_histogram.png', dpi=300, bbox_inches='tight')
plt.close()

# Question 2
print("\nQ2")
expected_duration = df_clean['duration_minutes'].mean()
variance = df_clean['duration_minutes'].var()
prob_greater_20 = (df_clean['duration_minutes'] > 20).mean()

print(f"  Expected ride duration: {expected_duration:.4f} minutes")
print(f"  Variance: {variance:.4f}")
print(f"  P(duration > 20 min): {prob_greater_20:.4f} ({prob_greater_20*100:.2f}%)")

# Question 3
print("\nQ3")
member_rides = df_clean[df_clean['member_casual'] == 'member']
prob_greater_20_given_member = (member_rides['duration_minutes'] > 20).mean()
print(f"  P(duration > 20 min | member): {prob_greater_20_given_member:.4f} ({prob_greater_20_given_member*100:.2f}%)")

# Question 4
print("\nQ4")
long_rides = df_clean[df_clean['duration_minutes'] > 25]
prob_member_given_long = (long_rides['member_casual'] == 'member').mean()
print(f"  P(member | duration > 25 min): {prob_member_given_long:.4f} ({prob_member_given_long*100:.2f}%)")

# Question 5
print("\nQ5")
electric_duration = df_clean[df_clean['rideable_type'] == 'electric_bike']['duration_minutes'].mean()
classic_duration = df_clean[df_clean['rideable_type'] == 'classic_bike']['duration_minutes'].mean()
print(f"  Expected duration (electric bike): {electric_duration:.4f} minutes")
print(f"  Expected duration (classic bike): {classic_duration:.4f} minutes")

# Question 6
print("\nQ6")
short_rides = df_clean[df_clean['duration_minutes'] < 10]
prob_electric_given_short = (short_rides['rideable_type'] == 'electric_bike').mean()
prob_classic_given_short = (short_rides['rideable_type'] == 'classic_bike').mean()
print(f"  P(electric | duration < 10 min): {prob_electric_given_short:.4f} ({prob_electric_given_short*100:.2f}%)")
print(f"  P(classic | duration < 10 min): {prob_classic_given_short:.4f} ({prob_classic_given_short*100:.2f}%)")
print(f"  Comment: Short rides (< 10 min) are more likely to use {'electric' if prob_electric_given_short > prob_classic_given_short else 'classic'} bikes.")


# Project Part: Markov Chain

# Find 3 most popular stations
station_activity = df_clean.groupby('start_station_name').size() + df_clean.groupby('end_station_name').size()
print("\nTop 3 most active stations:")
selected_stations = station_activity.nlargest(3).index.tolist()
for i, station in enumerate(selected_stations, 1):
    print(f"  {i}. {station}")

# Get estimate station capacities
station_capacities = {}
for station in selected_stations:
    # Get all trips from/to this station
    station_trips = df_clean[
        (df_clean['start_station_name'] == station) | 
        (df_clean['end_station_name'] == station)
    ].copy()
    station_capacities[station] = 60  

# Filter for weekdays only
df_clean['day_of_week'] = df_clean['started_at'].dt.dayofweek
df_weekdays = df_clean[df_clean['day_of_week'] < 5].copy()  

# Define time blocks: morning (6am - 12pm ) and evening (4pm - 10pm)
df_weekdays['hour'] = df_weekdays['started_at'].dt.hour
df_weekdays['time_block'] = 'other'
df_weekdays.loc[(df_weekdays['hour'] >= 6) & (df_weekdays['hour'] < 12), 'time_block'] = 'morning'
df_weekdays.loc[(df_weekdays['hour'] >= 16) & (df_weekdays['hour'] < 22), 'time_block'] = 'evening'
df_weekdays = df_weekdays[df_weekdays['time_block'] != 'other'].copy()

# Split time into 10-minute periods
df_weekdays['time_period'] = (
    df_weekdays['started_at'].dt.hour * 6 + 
    df_weekdays['started_at'].dt.minute // 10
)

# Implement Markov Chain

def estimate_station_capacity(station_name, df_data):
    station_data = df_data[
        (df_data['start_station_name'] == station_name) | 
        (df_data['end_station_name'] == station_name)
    ].copy()
    
    # Estimate capacity based on activity level
    # High-activity stations typically have 40-60 docks
    # Medium-activity: 30-40 docks
    # Low-activity: 20-30 docks
    
    total_activity = len(station_data)
    
    if total_activity > 50000:
        capacity = 60
    elif total_activity > 30000:
        capacity = 50
    elif total_activity > 15000:
        capacity = 40
    else:
        capacity = 35
    
    return capacity

def build_transition_matrix(station_name, df_data, time_block, capacity, period_length_min=10):
    station_data = df_data[
        ((df_data['start_station_name'] == station_name) | 
         (df_data['end_station_name'] == station_name)) &
        (df_data['time_block'] == time_block)
    ].copy()

    # Build initial transition matrix
    transitions = np.zeros((capacity + 1, capacity + 1), dtype=int)
    
    # Get all unique days
    station_data['date'] = station_data['started_at'].dt.date
    unique_dates = sorted(station_data['date'].unique())
    
    if time_block == 'morning':
        start_hour, end_hour = 6, 12
    else:  
        start_hour, end_hour = 16, 22
    
    # diverse transitions
    for date in unique_dates:
        day_data = station_data[station_data['date'] == date].copy()

        events = []
        departures = day_data[day_data['start_station_name'] == station_name].copy()
        for _, row in departures.iterrows():
            events.append({
                'time': row['started_at'],
                'type': 'departure',
                'change': -1
            })
        arrivals = day_data[day_data['end_station_name'] == station_name].copy()
        for _, row in arrivals.iterrows():
            events.append({
                'time': row['ended_at'],
                'type': 'arrival',
                'change': 1
            })
        
        events = sorted(events, key=lambda x: x['time'])
        num_periods = (end_hour - start_hour) * (60 // period_length_min)
        
        #net changes for each period
        period_net_changes = []
        for period in range(num_periods):
            period_start = pd.Timestamp.combine(date, pd.Timestamp(f"{start_hour:02d}:00:00").time())
            period_start = period_start + pd.Timedelta(minutes=period * period_length_min)
            period_end = period_start + pd.Timedelta(minutes=period_length_min)
            
            net_change = 0
            for event in events:
                if period_start <= event['time'] < period_end:
                    net_change += event['change']
            period_net_changes.append(net_change)
        
        # Use multiple initial states
        initial_states_to_try = [
            int(capacity * 0.2),
            int(capacity * 0.4),
            int(capacity * 0.6),
            int(capacity * 0.8)
        ]
        
        for initial_bikes in initial_states_to_try:
            current_bikes = initial_bikes
            
            for period in range(num_periods):
                net_change = period_net_changes[period]
                
                bikes_before = int(np.clip(current_bikes, 0, capacity))
                
                current_bikes = current_bikes + net_change
                bikes_after = int(np.clip(current_bikes, 0, capacity))
                
                if bikes_before >= 0 and bikes_before <= capacity:
                    transitions[bikes_before, bikes_after] += 1
    
    # Convert to probabilities
    transition_matrix = np.zeros((capacity + 1, capacity + 1))
    for i in range(capacity + 1):
        row_sum = transitions[i, :].sum()
        if row_sum > 0:
            transition_matrix[i, :] = transitions[i, :] / row_sum
        else:
            transition_matrix[i, i] = 1.0
    
    return transition_matrix

#π = πP
def compute_stationary_distribution(transition_matrix):
    eigenvalues, eigenvectors = np.linalg.eig(transition_matrix.T)
    
    idx = np.argmin(np.abs(eigenvalues - 1.0))
    stationary = np.real(eigenvectors[:, idx])
    
    stationary = stationary / stationary.sum()
    
    stationary = np.maximum(stationary, 0)
    stationary = stationary / stationary.sum()
    
    return stationary

# Process each station
results = {}

for station_idx, station_name in enumerate(selected_stations, 1):
    print(f"\nStation {station_idx}: {station_name}")

    capacity = estimate_station_capacity(station_name, df_weekdays)
    print(f"\nEstimated capacity: {capacity} docks")
    station_capacities[station_name] = capacity
    
    results[station_name] = {
        'capacity': capacity,
        'morning': {},
        'evening': {}
    }
    
    # Build transition matrices
    for time_block in ['morning', 'evening']:
        print(f"\n  {time_block} transition matrix")
        transition_matrix = build_transition_matrix(
            station_name, df_weekdays, time_block, capacity, period_length_min=10
        )
        
        if transition_matrix is not None:
            stationary = compute_stationary_distribution(transition_matrix)
            
            results[station_name][time_block] = {
                'transition_matrix': transition_matrix,
                'stationary_distribution': stationary
            }
            
            #summary
            expected_bikes = np.sum(stationary * np.arange(capacity + 1))
            std_bikes = np.sqrt(np.sum(stationary * (np.arange(capacity + 1) - expected_bikes)**2))
            
            print(f"  Expected number of bikes: {expected_bikes:.2f}")
            print(f"  Standard deviation: {std_bikes:.2f}")
            print(f"  Most likely state: {np.argmax(stationary)} bikes")
            print(f"  P(empty): {stationary[0]:.4f}")
            print(f"  P(full): {stationary[capacity]:.4f}\n")

# Visualization and Insights

fig, axes = plt.subplots(3, 2, figsize=(16, 12))
fig.suptitle('Stationary Distributions: Number of Available Bikes', fontsize=16, fontweight='bold')

for idx, station_name in enumerate(selected_stations):
    capacity = results[station_name]['capacity']
    
    for block_idx, time_block in enumerate(['morning', 'evening']):
        if time_block in results[station_name] and 'stationary_distribution' in results[station_name][time_block]:
            stationary = results[station_name][time_block]['stationary_distribution']
            ax = axes[idx, block_idx]
            
            ax.bar(range(capacity + 1), stationary, alpha=0.7, edgecolor='black')
            ax.set_xlabel('Number of Available Bikes', fontsize=10)
            ax.set_ylabel('Probability', fontsize=10)
            ax.set_title(f'{station_name}\n{time_block.capitalize()} Block', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            expected = np.sum(stationary * np.arange(capacity + 1))
            ax.axvline(expected, color='red', linestyle='--', linewidth=2, label=f'Expected: {expected:.1f}')
            ax.legend()

plt.tight_layout()
plt.savefig('stationary_distributions.png', dpi=300, bbox_inches='tight')
plt.close()

# detailed insights

for station_name in selected_stations:
    print(f"\n{station_name} (Capacity: {results[station_name]['capacity']} docks):")
    print("-" * 60)
    
    for time_block in ['morning', 'evening']:
        if time_block in results[station_name] and 'stationary_distribution' in results[station_name][time_block]:
            stationary = results[station_name][time_block]['stationary_distribution']
            capacity = results[station_name]['capacity']
            
            expected = np.sum(stationary * np.arange(capacity + 1))
            std = np.sqrt(np.sum(stationary * (np.arange(capacity + 1) - expected)**2))
            most_likely = np.argmax(stationary)
            prob_empty = stationary[0]
            prob_full = stationary[capacity]
    
            
            print(f"\n  {time_block.capitalize()} Block:")
            print(f"    Expected bikes: {expected:.2f} ({expected/capacity*100:.1f}% of capacity)")
            print(f"    Standard deviation: {std:.2f}")
            print(f"    Most likely state: {most_likely} bikes")
            print(f"    P(empty): {prob_empty:.4f} ({prob_empty*100:.2f}%)")
            print(f"    P(full): {prob_full:.4f} ({prob_full*100:.2f}%)")


