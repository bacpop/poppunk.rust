# PopPUNK

PopPUNK clusters bacterial genome assemblies from core and accessory genomic distances. It persists the inputs and derived pairwise relationships needed to build, query, and quality-control a database.

## Language

**Sketch database**:
The paired sketch metadata (`.skm`) and sketch data (`.skd`) files for one collection of genome assemblies. The two files share a format version and are consumed as one unit.
_Avoid_: sketch file, sketch metadata

**Genomic distance**:
A paired core and accessory dissimilarity measurement between two genome assemblies. Its values are inputs to later model and clustering steps.
_Avoid_: cluster distance

**Cluster assignment**:
The membership of each genome assembly in a PopPUNK cluster. It is a downstream result that can remain stable when the underlying genomic distances change.
_Avoid_: cluster result
