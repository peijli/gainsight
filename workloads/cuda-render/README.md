# A Simple CUDA Renderer

A parallel renderer in CUDA that draws colored circles.

The directory `/render` contains an implementation of renderer that draws colored circles.
You can run the reference binary with `render/render_ref_x86 --size 256x256 rgb` to draw three circles on a 256x256 canvas.

```
Usage: ./render [options] scenename
Valid scenenames are: rgb, rgby, rand10k, rand100k, rand1M, biglittle, littlebig, pattern, micro2M,
                      bouncingballs, fireworks, hypnosis, snow, snowsingle
Program Options:
  -r  --renderer <cpuref/cuda>  Select renderer: ref or cuda (default=cuda)
  -s  --size  <INT>             Rendered image size: <INT>x<INT> pixels (default=1024)
  -b  --bench <START:END>       Run for frames [START,END) (default=[0,1))
  -c  --check                   Check correctness of CUDA output against CPU reference
  -i  --interactive             Render output to interactive display
  -f  --file  <FILENAME>        Output file name (FILENAME_xxxx.ppm) (default=output)
  -?  --help                    This message
```

This code is adopted from the Stanford CS149 course offered in the Fall 2024 quarter.
