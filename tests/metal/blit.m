// macOS end of the local device conformance test. No network or disk IO.
// Framing: three little-endian uint64_t (op, offset, bytes), optional data.
// Acknowledge only after completion. The Linux half verifies every byte.
@import Foundation;
@import Metal;

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> buffer = [device newBufferWithLength:128u << 20 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> stage = [device newBufferWithLength:1u << 20 options:MTLResourceStorageModeShared];
        if (!device || !queue || !buffer || !stage) {
            fprintf(stderr, "Metal unavailable\n");
            return 1;
        }
        fprintf(stderr, "Metal: %s unified=%u storage=private\n",
                device.name.UTF8String, (unsigned)device.hasUnifiedMemory);
        for (;;) {
            @autoreleasepool {
                uint64_t frame[3];
                size_t n = fread(frame, 1, sizeof frame, stdin);
                if (!n && feof(stdin)) return 0;
                if (n != sizeof frame) return 2;
                uint64_t op = frame[0], offset = frame[1], bytes = frame[2];
                if ((op != 1 && op != 2) || !bytes || bytes > stage.length ||
                    offset > buffer.length - bytes || (offset & 3)) return 3;
                if (op == 1 && fread(stage.contents, 1, bytes, stdin) != bytes) return 4;
                NSUInteger size = (bytes + 3) & ~(NSUInteger)3;
                if (op == 1) memset((char *)stage.contents + bytes, 0, size - bytes);
                id<MTLCommandBuffer> command = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
                if (!blit) return 5;
                [blit copyFromBuffer:op == 1 ? stage : buffer sourceOffset:op == 1 ? 0 : offset
                            toBuffer:op == 1 ? buffer : stage destinationOffset:op == 1 ? offset : 0
                                size:size];
                [blit endEncoding];
                [command commit];
                [command waitUntilCompleted];
                if (command.status != MTLCommandBufferStatusCompleted) return 6;
                if (putchar('K') == EOF) return 7;
                if (op == 2 && fwrite(stage.contents, 1, bytes, stdout) != bytes) return 8;
                if (fflush(stdout)) return 9;
            }
        }
    }
}
