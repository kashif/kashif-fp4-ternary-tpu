/*
 * Activation memory: 4 rows x 4 ternary elements (2 bits each).
 *
 * Read through a SINGLE port, addressed by (row, elem) -- the
 * time-multiplexed single PE only ever computes one (row,col) output
 * at a time (see control.v), so there is no skewed wavefront and no
 * need for concurrent per-row read ports. Output is ternary 0 when
 * not enabled.
 */

`default_nettype none

module memory_a (
    input  wire       clk,
    input  wire       write_enable,
    input  wire [1:0] write_line,      // row 0..3
    input  wire [1:0] write_elem,      // element 0..3
    input  wire [1:0] data_in,
    input  wire       read_enable,
    input  wire [1:0] read_row,        // row 0..3
    input  wire [1:0] read_elem,       // element 0..3
    output wire [1:0] data_out         // one ternary operand
);

    reg [1:0] mem [0:3][0:3];

    always @(posedge clk) begin
        if (write_enable)
            mem[write_line][write_elem] <= data_in;
    end

    assign data_out = read_enable ? mem[read_row][read_elem] : 2'd0;

endmodule
