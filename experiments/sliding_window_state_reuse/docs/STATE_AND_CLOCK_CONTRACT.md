# State and clock contract

V2C and C2V map solely by stable surviving edge IDs. Every first sweep refreshes checks before variable updates. A mapped posterior is state; physical L is immutable. Node state records R and source-specific gamma/offset/interval slots. Window-local modes reset node and schedule state before copying messages. Persistent-clock reset modes reconstruct control position while resetting inference history.

A completed sweep is the snapshot boundary. The next intervention stays pending until the next sweep starts. Shift and map first, then execute the intervention. PriorTilt padding fills exactly elapsed interval slots. Clock events are keyed by physical shot, family namespace, absolute event ordinal and global variable, with window index also keyed for reset policies. Active signatures are invalidated at a shift and preserve dense synchronous order.

Stop after a completed full-window valid sweep, or take the last live candidate at cap. Evaluate and commit the retiring prefix once. Invalid commitments force advancement and retain the sticky failure flag.
