#include <stdio.h>

int main(void) {
    FILE *f = fopen("darshan_test_data.txt", "w");
    if (!f) {
        perror("fopen");
        return 1;
    }

    for (int i = 0; i < 10000; i++) {
        fprintf(f, "HPC I/O test line %d\n", i);
    }
    fclose(f);

    f = fopen("darshan_test_data.txt", "r");
    if (!f) {
        perror("fopen");
        return 1;
    }

    char buffer[256];
    int count = 0;
    while (fgets(buffer, sizeof(buffer), f)) {
        count++;
    }
    fclose(f);

    printf("Successfully read %d lines.\n", count);
    return 0;
}
