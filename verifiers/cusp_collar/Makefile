CC ?= cc
CFLAGS = -O3 -std=c11 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fPIC
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  LIB = libcusp_core.dylib
  LDFLAGS = -shared -lm
else
  LIB = libcusp_core.so
  LDFLAGS = -shared -lm
endif

all: $(LIB)

$(LIB): cusp_core.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

clean:
	rm -f libcusp_core.dylib libcusp_core.so
