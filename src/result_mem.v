/*
 * Result memory: 16 accumulators (4x4, row-major), 7-bit signed each.
 *
 * Replaces the array's 16 per-PE accumulator registers with a single
 * addressed store, written once per (row,col) output as the
 * time-multiplexed PE finishes it (see control.v, single-PE wiring
 * in tpu.v) and read back by STORE at any time after -- the same
 * "any output, any time" contract the parallel array offered.
 *
 * Async reset (matches pe.v's c_reg): a STORE issued before any RUN
 * reads a defined 0, not X.
 */

`default_nettype none

module result_mem (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              write_enable,
    input  wire [1:0]        write_row,
    input  wire [1:0]        write_col,
    input  wire signed [6:0] write_data,
    input  wire [1:0]        read_row,
    input  wire [1:0]        read_col,
    output wire signed [6:0] read_data
);

    reg signed [6:0] acc [0:3][0:3];

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : row
            for (c = 0; c < 4; c = c + 1) begin : col
                always @(posedge clk or negedge rst_n) begin
                    if (!rst_n)
                        acc[r][c] <= 7'sd0;
                    else if (write_enable && write_row == r[1:0] && write_col == c[1:0])
                        acc[r][c] <= write_data;
                end
            end
        end
    endgenerate

    assign read_data = acc[read_row][read_col];

endmodule
