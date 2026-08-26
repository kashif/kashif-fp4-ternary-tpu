/*
 * Weight memory: 4 columns x 4 E2M1 (NVFP4) / INT4 4-bit values.
 *
 * Read through a SINGLE port, addressed by (col, elem) -- same
 * rationale as memory_a.v. Output is 0 when not enabled.
 */

`default_nettype none

module memory_b (
    input  wire        clk,
    input  wire        write_enable,
    input  wire [1:0]  write_line,      // column 0..3
    input  wire [1:0]  write_elem,      // contraction step 0..3
    input  wire [3:0]  data_in,
    input  wire        read_enable,
    input  wire [1:0]  read_col,        // column 0..3
    input  wire [1:0]  read_elem,       // step 0..3
    output wire [3:0]  data_out         // one E2M1/INT4 nibble
);

    reg [3:0] mem [0:3][0:3];

    always @(posedge clk) begin
        if (write_enable)
            mem[write_line][write_elem] <= data_in;
    end

    assign data_out = read_enable ? mem[read_col][read_elem] : 4'd0;

endmodule
