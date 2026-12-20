PROBES := llama_process llama_memory_clear llama_state_seq_get_size llama_state_seq_get_data \
    llama_state_seq_set_data pc_hash pc_commit pc_read_page cc_metrics_read

.PHONY: probe
probe: $(OUT)
	$(CC) -std=gnu11 -Wall -Wextra -Werror -O2 $(INCLUDES) -c ../benchmarks/prompts/probe.c -o ../build/probe.o
	$(CXX) -std=c++17 -Wall -Wextra -O2 $(INCLUDES) \
		-DENGINE_HASH='"$(shell sha256sum $(LIBS) | cut -c1-64 | sha256sum | cut -c1-64)"' \
		main.cpp engine.cpp boundary.cpp checkpoint.cpp driver.cpp session.cpp ../build/probe.o ../build/sha256.o $(LINK) \
		$(foreach f,$(PROBES),-Wl,--wrap=$(f)) -o ../build/ctx-probe
