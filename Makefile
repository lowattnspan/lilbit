CC ?= cc
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),arm64)
  ARCH ?= -mcpu=native
else ifeq ($(UNAME_M),aarch64)
  ARCH ?= -mcpu=native
else
  ARCH ?= -march=native
endif
CFLAGS ?= -O3 $(ARCH) -ffast-math -Wall -Wno-unused-result
lilbit: lilbit.c
	$(CC) $(CFLAGS) -o $@ $< -lm -lpthread
clean:
	rm -f lilbit
