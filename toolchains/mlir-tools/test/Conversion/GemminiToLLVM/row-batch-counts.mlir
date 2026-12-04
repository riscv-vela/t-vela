// RUN: %python %S/check-row-batches.py npu-opt

// Host elementwise batch streams for 1-16 batches per row, full / partial /
// tail, row views and flat buffers, on 1x16 and 4x8 (see
// check-row-batches.py): no CPU row loop, captures within 256 entries and
// four levels, static commands bounded in the batch count.
