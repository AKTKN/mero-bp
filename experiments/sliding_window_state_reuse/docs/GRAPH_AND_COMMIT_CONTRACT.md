# Graph and commit contract

Prepare ordered H/O, physical probabilities and semantic detector blocks once. Each edge is identified by its global row and global column. A column is owned by its earliest detector block and has a last-support block. The plan requires full visibility of committed support and the final window commits every remaining column, including the readout block.

The window engine reads raw syndrome bits for the initially visible rows and later newly admitted rows. It XORs committed column parity into a separate pending parity buffer. The same immutable decision updates the observable word exactly once. Retired residual bits contribute to invalid-check counts and the sticky U flag. A test correction bit vector is optional. Observable labels are confined to the evaluator.
