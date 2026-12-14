# NUMA placement for lazy DRAM L1

A standalone MP server can outlive its workers. Choose the placement of each
tagged DRAM pool once at creation. Keep one tensor and one address manager so
that transfer code can continue to use a base pointer plus offsets.

* Omitted `numa_sizes_gb` leaves the existing allocation path unchanged.
* `"auto"` counts visible devices by their PCI NUMA node, excluding nodes
  outside the thread's allowed memory set. Apportion whole pin chunks by count
  with largest remainders and stable node-ID ties. Missing topology is an
  error with an explicit-layout alternative.
* An object maps decimal node IDs to exact positive GiB quotas, in 64 MiB
  units. Validate the sum and allowed nodes before mapping. This lets a
  deployment account for other host allocations without probing any GPU.

The Linux platform reserves one aligned anonymous range and calls native
`mbind(MPOL_BIND)` on successive subranges before touching pages. Cycle over
nodes in bounded runs so the initial prefix can cover multiple nodes. The
layout sets capacity by node, not the destination of a particular worker's KV.
It does not reserve physical memory in advance.

Reuse lazy registration and publish only a successfully registered prefix.
An initial failure aborts pool creation. A background failure stops growth at
the first gap. Stop and join the worker before releasing registrations in
reverse order on the owning device. Tensor views retain the mapping until
their last reference is dropped.
