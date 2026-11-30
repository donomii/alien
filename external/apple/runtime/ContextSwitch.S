// Fiber context switch for arm64 (AAPCS64), Apple build of the CUDA compat runtime.
//
// void alien_apple_switch_context(void** saveStackPointer, void* newStackPointer)
//   Saves the callee-saved registers of the caller on its stack, stores the stack pointer in *saveStackPointer and
//   continues the context whose stack pointer is newStackPointer.
//
// void alien_apple_fiber_entry()
//   First code a new fiber runs. Its initial frame holds the entry function in x19 and its argument in x20.

    .text
    .globl _alien_apple_switch_context
    .p2align 2
_alien_apple_switch_context:
    sub sp, sp, #176
    stp x19, x20, [sp, #0]
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    mov x9, sp
    str x9, [x0]
    mov sp, x1
    ldp x19, x20, [sp, #0]
    ldp x21, x22, [sp, #16]
    ldp x23, x24, [sp, #32]
    ldp x25, x26, [sp, #48]
    ldp x27, x28, [sp, #64]
    ldp x29, x30, [sp, #80]
    ldp d8, d9, [sp, #96]
    ldp d10, d11, [sp, #112]
    ldp d12, d13, [sp, #128]
    ldp d14, d15, [sp, #144]
    add sp, sp, #176
    ret

    .globl _alien_apple_fiber_entry
    .p2align 2
_alien_apple_fiber_entry:
    mov x29, #0
    mov x0, x20
    blr x19
    brk #0
