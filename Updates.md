# GainSight WiP Feature Documentation

> [!note]
> This describes work that was still in progress when the repository was archived (December 2026). It was never documented on the wiki or shipped in a released Docker image.

The following documentation explains the process of calculating memory device ratios for heterogeneous memory systems, determinig the Pareto-optimal memory composition based on data retention characteristics measured from backend profiling data.

## Memory Device Ratio Calculation Process

The script calculates ratios for heterogeneous memory composition using the following key steps:

### 1. **Lifetime Analysis**
The script analyzes the lifetime of data in memory (in microseconds) from profiling data to determine what type of memory is most suitable:

```Python
# count the number of entries in sub_df with "Lifetime in us" less than each retention value
retention_portions["silicon"] = (sub_df["Lifetime in us"] < ret_dict["silicon"]).sum() / sub_df.shape[0]
retention_portions["hybrid"] = ((sub_df["Lifetime in us"] > ret_dict["silicon"]) & (sub_df["Lifetime in us"] < ret_dict["hybrid"])).sum() / sub_df.shape[0]
retention_portions["edram"] = (sub_df["Lifetime in us"] > ret_dict["hybrid"]).sum() / sub_df.shape[0]
print(f"Retention Portions: {retention_portions}")
```

### 2. **Retention-Based Classification**
The script uses predefined retention values for different memory types:
Silicon-based 3T GCRAM, Hybrid 2T GCRAM, and 1T1C eDRAM, in the order of increasing retention time and decreasing area efficiency.

Based on data lifetime, it classifies which portion of data should go to each memory type:
- Data with lifetime < silicon retention -> Silicon GCRAM
- Data with lifetime between silicon and hybrid retention -> Hybrid GCRAM
- Data with lifetime > hybrid retention -> eDRAM

### 3. **Heterogeneous Memory Composition**

The final ratios determine:
- **Capacity allocation**: What percentage of total memory capacity should be each memory type
- **Read/Write distribution**: How reads/writes are distributed across memory types
- **Energy calculation**: Weighted energy based on the ratio of operations to each memory type
- **Area calculation**: Weighted area based on capacity ratios and device-specific area per bit

### 4. **Key Calculations**

The script computes heterogeneous metrics by multiplying base metrics with retention portions:

```Python
# Read and write counts of each memory type
hetero_reads = { key : value * num_reads for key, value in retention_portions.items() }
hetero_writes = { key : value * num_writes for key, value in retention_portions.items() }
```

### Summary

The ratio calculation is fundamentally based on **temporal locality** - data that lives shorter goes to faster but less dense memory (Silicon GCRAM), while data that lives longer goes to denser but slower memory (eDRAM). The ratios are computed as the fraction of memory addresses that fall into each lifetime category, which then determines the heterogeneous memory system composition for optimal energy and area efficiency.
