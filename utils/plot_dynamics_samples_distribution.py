import matplotlib.pyplot as plt

fp = open("training_results/00_ADR_worst/adr_samples.txt", "r")

data1 = []
data2 = []
data3 = []
for line in fp.readlines():
    nominal_string, sampled_string = line.split(" - ")

    sampled_values = sampled_string[1:-2].split(" ")

    while "" in sampled_values:
        sampled_values.remove("")

    data1.append(float(sampled_values[1]))
    data2.append(float(sampled_values[2]))
    data3.append(float(sampled_values[3]))
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)

axes[0].hist(data1, bins=50, range=(min(data1), max(data1)))
axes[0].set_title("Thigh")

axes[1].hist(data2, bins=50, range=(min(data2), max(data2)))
axes[1].set_title("Leg")

axes[2].hist(data3, bins=50, range=(min(data3), max(data3)))
axes[2].set_title("Foot")

for ax in axes:
    ax.set_xlabel("Value")

axes[0].set_ylabel("Frequency")

plt.tight_layout()
plt.show()