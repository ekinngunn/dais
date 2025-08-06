import csv

def calculate_column_averages(csv_filename):
    # Initialize a list to store column sums and counts
    column_sums = [0.0] * 50  # Assuming you have 50 columns
    column_counts = [0] * 50

    # Read the CSV file and update column sums and counts
    with open(csv_filename, mode='r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip the header row if it exists
        for row in reader:
            for i, value in enumerate(row):
                column_sums[i] += float(value)
                column_counts[i] += 1

    # Calculate column averages
    column_averages = [sum / count if count > 0 else 0.0 for sum, count in zip(column_sums, column_counts)]

    return column_averages

# Example usage:
csv_filename = '20latent_server.csv'  # Replace with your CSV filename
averages = calculate_column_averages(csv_filename)
print(averages)