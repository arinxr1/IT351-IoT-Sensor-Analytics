"""Regenerate the compact dashboard dataset from the team's cleaned CSV."""
import argparse
from dashboard_data import DATA, load_hourly

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cleaned_csv')
    args = parser.parse_args()
    hourly, _ = load_hourly(args.cleaned_csv)
    hourly.to_csv(DATA / 'hourly_sensor_data.csv', index=False)
    print(f'Saved {len(hourly)} hourly observations.')
