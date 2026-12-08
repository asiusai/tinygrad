PHDRS { code PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); dyn PT_DYNAMIC FLAGS(6); }
SECTIONS {
 . = 0;
 .text : { *(.text .text.*) } :code
 .plt : { *(.plt) } :code
 .rodata : { *(.rodata .rodata.*) } :code
 .hash : { *(.hash) } :code
 .dynsym : { *(.dynsym) } :code
 .dynstr : { *(.dynstr) } :code
 .rela.dyn : { *(.rela.dyn) } :code
 .rela.plt : { *(.rela.plt) } :code
 . = ALIGN(4096);
 .dynamic : { *(.dynamic) } :data :dyn
 .got : { *(.got) *(.got.plt) } :data
 .data : { *(.data .data.* .sdata .sdata.*) } :data
 .bss : { *(.bss .bss.* .sbss .sbss.*) } :data
 /DISCARD/ : { *(.note .note.* .comment .gnu.hash) }
}
