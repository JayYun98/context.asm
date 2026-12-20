BUILD ?= ../build/rdma-work
NASM ?= nasm
CFLAGS ?= -O2 -g
RDMALIBS ?= -lrdmacm
COMPILE = $(CC) $(CPPFLAGS) -I.. $(CFLAGS) -Wall -Wextra -Werror -std=c11
LIB = $(BUILD)/libcontext-rdma.a

.PHONY: all test hardware
all: $(LIB) hardware
hardware: $(BUILD)/rdma-peer
test: $(BUILD)/test-rdma
	$<

$(BUILD):
	mkdir -p $@

$(BUILD)/context.o: ../src/context.asm $(wildcard ../src/*.inc) | $(BUILD)
	$(NASM) -I ../src/ -Wall -Werror -f elf64 $< -o $@

$(BUILD)/%.o: %.c context_rdma.h stream.h ../context.h | $(BUILD)
	$(COMPILE) -c $< -o $@

$(LIB): $(BUILD)/peer.o $(BUILD)/rsocket.o
	$(AR) rcs $@ $^

$(BUILD)/test-rdma: $(BUILD)/test.o $(BUILD)/peer.o $(BUILD)/context.o
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/rdma-peer: $(BUILD)/exercise.o $(LIB) $(BUILD)/context.o
	$(CC) $(LDFLAGS) -o $@ $^ $(RDMALIBS) $(LDLIBS)

.PHONY: shared test-shared
shared: $(BUILD)
	$(MAKE) -C .. paged
	$(COMPILE) -shared -fPIC -Wl,-z,defs peer.c rsocket.c -o $(BUILD)/libcontext-rdma.so \
		-L../build -lcontext-paged -Wl,-rpath,'$$ORIGIN/..' $(RDMALIBS)

test-shared: $(BUILD)
	$(MAKE) -C .. paged
	$(COMPILE) -shared -fPIC -Wl,-z,defs peer.c test.c -o $(BUILD)/libtest-stream.so \
		-L../build -lcontext-paged -Wl,-rpath,'$$ORIGIN/..'
