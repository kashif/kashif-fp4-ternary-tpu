/*
 * NVFP4 ternary mini-TPU core: control + operand memories + ONE
 * time-multiplexed PE + result memory + result mux.
 *
 * Computes C = A x W with A a 4x4 ternary activation matrix and W a
 * 4x4 E2M1 (NVFP4) weight matrix, in the x2 integer domain. Results
 * are exact 7-bit signed values (max |C| = 48), read out one byte at
 * a time via STORE. K = 4 divides the NVFP4 16-element block exactly
 * (4 tiles per block). Activation functions are host-side by design --
 * they are only correct after cross-tile accumulation.
 *
 * A single PE computes all 16 outputs sequentially (see control.v) --
 * the same datapath as the original 16-PE parallel array, reused
 * sixteen times per RUN. This is free: RUN's ~81-cycle latency is
 * still a small fraction of the ~1500 SPI clocks a RUN's operands
 * take to load, and removes the multi-port memory reads and per-PE
 * accumulator registers a spatial 4x4 array required.
 */

`default_nettype none

module tpu (
    input  wire        clk,
    input  wire        rst_n,

    input  wire [15:0] instruction,
    output wire        ready_to_send,
    output wire [7:0]  result
);

    wire        pe_we;
    wire        pe_clr;
    wire        int4_mode;
    wire [1:0]  store_row, store_col;

    wire [1:0]  mema_data_in;
    wire        mema_write_enable;
    wire [1:0]  mema_write_line;
    wire [1:0]  mema_write_elem;
    wire        mema_read_enable;
    wire [1:0]  mema_read_row;
    wire [1:0]  mema_read_elem;

    wire [3:0]  memb_data_in;
    wire        memb_write_enable;
    wire [1:0]  memb_write_line;
    wire [1:0]  memb_write_elem;
    wire        memb_read_enable;
    wire [1:0]  memb_read_col;
    wire [1:0]  memb_read_elem;

    wire        result_write_enable;
    wire [1:0]  result_write_row;
    wire [1:0]  result_write_col;

    wire [1:0]  pe_a_in;
    wire [3:0]  pe_b_in;
    wire signed [6:0] pe_c_out;
    wire signed [6:0] selected;

    control control_unit (
        .clk                  (clk),
        .rst_n                (rst_n),
        .instruction          (instruction),
        .pe_we                (pe_we),
        .pe_clr               (pe_clr),
        .int4_mode            (int4_mode),
        .store_row            (store_row),
        .store_col            (store_col),
        .mema_data_in         (mema_data_in),
        .mema_write_enable    (mema_write_enable),
        .mema_write_line      (mema_write_line),
        .mema_write_elem      (mema_write_elem),
        .mema_read_enable     (mema_read_enable),
        .mema_read_row        (mema_read_row),
        .mema_read_elem       (mema_read_elem),
        .memb_data_in         (memb_data_in),
        .memb_write_enable    (memb_write_enable),
        .memb_write_line      (memb_write_line),
        .memb_write_elem      (memb_write_elem),
        .memb_read_enable     (memb_read_enable),
        .memb_read_col        (memb_read_col),
        .memb_read_elem       (memb_read_elem),
        .result_write_enable  (result_write_enable),
        .result_write_row     (result_write_row),
        .result_write_col     (result_write_col),
        .ready_to_send        (ready_to_send)
    );

    memory_a memory_act (
        .clk          (clk),
        .write_enable (mema_write_enable),
        .write_line   (mema_write_line),
        .write_elem   (mema_write_elem),
        .data_in      (mema_data_in),
        .read_enable  (mema_read_enable),
        .read_row     (mema_read_row),
        .read_elem    (mema_read_elem),
        .data_out     (pe_a_in)
    );

    memory_b memory_wgt (
        .clk          (clk),
        .write_enable (memb_write_enable),
        .write_line   (memb_write_line),
        .write_elem   (memb_write_elem),
        .data_in      (memb_data_in),
        .read_enable  (memb_read_enable),
        .read_col     (memb_read_col),
        .read_elem    (memb_read_elem),
        .data_out     (pe_b_in)
    );

    // One PE, time-multiplexed across all 16 outputs. a_out/b_out are
    // systolic pass-through ports for neighboring PEs -- unused here
    // (no neighbors), left unconnected so synthesis drops a_reg/b_reg
    // (the pipeline regs a gl_preheat RUN used to exist to flush).
    pe pe_inst (
        .clk    (clk),
        .rst_n  (rst_n),
        .we     (pe_we),
        .clr    (pe_clr),
        .int4   (int4_mode),
        .a_in   (pe_a_in),
        .b_in   (pe_b_in),
        .a_out  (),
        .b_out  (),
        .c_out  (pe_c_out)
    );

    result_mem result_store (
        .clk          (clk),
        .rst_n        (rst_n),
        .write_enable (result_write_enable),
        .write_row    (result_write_row),
        .write_col    (result_write_col),
        .write_data   (pe_c_out),
        .read_row     (store_row),
        .read_col     (store_col),
        .read_data    (selected)
    );

    // Sign-extend the 7-bit accumulator to the 8-bit result port
    assign result = {selected[6], selected};

endmodule
