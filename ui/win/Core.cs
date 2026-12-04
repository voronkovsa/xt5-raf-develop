// The Rust core (src/lib.rs, `mod ffi`; the C declarations are in ui/mac/Sources/CXt5/include/xt5.h) as seen from C#.
using System.Runtime.InteropServices;
using System.Text;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32.SafeHandles;

namespace XT5Develop;

/// What the user chooses. Zero temperature and tint are the white balance the camera recorded with the shot.
readonly record struct Look(uint Film, float Temp = 0, float Tint = 0, float Ev = 0);

static class Core
{
    [DllImport("xt5")] static extern uint xt5_film_count();
    [DllImport("xt5")] static extern nint xt5_film_name(uint film);
    [DllImport("xt5")] internal static extern Frame xt5_open([MarshalAs(UnmanagedType.LPUTF8Str)] string path, [Out] byte[] err, nuint errLen);
    [DllImport("xt5")] internal static extern void xt5_close(nint frame);
    [DllImport("xt5")] internal static extern void xt5_info(Frame frame, [Out] byte[] text, nuint len);
    [DllImport("xt5")] internal static extern void xt5_preview_size(Frame frame, uint step, out uint width, out uint height);
    [DllImport("xt5")] internal static extern void xt5_preview(Frame frame, uint film, float temp, float tint, float ev, uint step, [Out] byte[] rgba);
    [DllImport("xt5")] internal static extern void xt5_histogram(byte[] rgba, nuint pixels, [Out] uint[] bins);
    [DllImport("xt5")] internal static extern void xt5_size(Frame frame, out uint width, out uint height);
    [DllImport("xt5")] static extern uint xt5_crop_size();
    [DllImport("xt5")] internal static extern int xt5_crop(Frame frame, uint film, float temp, float tint, float ev, uint x, uint y, [Out] byte[] rgba, [Out] byte[] err, nuint errLen);
    [DllImport("xt5")] internal static extern int xt5_export(Frame frame, uint film, float temp, float tint, float ev, [MarshalAs(UnmanagedType.LPUTF8Str)] string path, [Out] byte[] err, nuint errLen);

    public static readonly string[] Films = [.. Enumerable.Range(0, (int)xt5_film_count()).Select(i => Marshal.PtrToStringUTF8(xt5_film_name((uint)i))!)];
    /// Side of the square `Frame.Crop` returns, in pixels.
    public static readonly int CropSide = (int)xt5_crop_size();

    /// The NUL-terminated UTF-8 text the core wrote into `buffer`.
    internal static string Text(byte[] buffer)
    {
        int n = Array.IndexOf(buffer, (byte)0);
        return Encoding.UTF8.GetString(buffer, 0, n < 0 ? buffer.Length : n);
    }

    /// The core's upright RGBA as a picture WPF can draw from any thread. Changes `rgba`: WPF has no RGBA format.
    internal static BitmapSource Bitmap(byte[] rgba, int width, int height)
    {
        for (int i = 0; i < rgba.Length; i += 4) (rgba[i], rgba[i + 2]) = (rgba[i + 2], rgba[i]);
        var bitmap = BitmapSource.Create(width, height, 96, 96, PixelFormats.Bgr32, null, rgba, width * 4);
        bitmap.Freeze();
        return bitmap;
    }
}

/// A decoded RAF in the core. Never changed after opening, so it may be used from any thread; a call that is under
/// way keeps it alive when it is disposed of meanwhile.
sealed class Frame : SafeHandleZeroOrMinusOneIsInvalid
{
    Frame() : base(true) { }

    protected override bool ReleaseHandle()
    {
        Core.xt5_close(handle);
        return true;
    }

    public static Frame Open(string path)
    {
        var err = new byte[512];
        var frame = Core.xt5_open(path, err, (nuint)err.Length);
        return frame.IsInvalid ? throw new InvalidOperationException(Core.Text(err)) : frame;
    }

    /// What the camera recorded about the shot, as label and value.
    public KeyValuePair<string, string>[] Info
    {
        get
        {
            var text = new byte[2048];
            Core.xt5_info(this, text, (nuint)text.Length);
            return [.. Core.Text(text).Split('\n').Select(line => line.Split('\t', 2)).Where(kv => kv.Length == 2).Select(kv => KeyValuePair.Create(kv[0], kv[1]))];
        }
    }

    /// The fast preview and, if asked, its histogram (256 counts for red, green, blue).
    public (BitmapSource Image, uint[] Histogram) Preview(Look look, uint step, bool histogram = false)
    {
        Core.xt5_preview_size(this, step, out uint w, out uint h);
        var (rgba, bins) = (new byte[w * h * 4], new uint[histogram ? 768 : 0]);
        Core.xt5_preview(this, look.Film, look.Temp, look.Tint, look.Ev, step, rgba);
        if (histogram) Core.xt5_histogram(rgba, w * h, bins);
        return (Core.Bitmap(rgba, (int)w, (int)h), bins);
    }

    /// Size of the full-size picture, in pixels.
    public Size Size
    {
        get
        {
            Core.xt5_size(this, out uint w, out uint h);
            return new Size(w, h);
        }
    }

    /// The square of the full-size picture whose top-left corner is the pixel (x, y).
    public BitmapSource Crop(Look look, int x, int y)
    {
        var (err, rgba) = (new byte[512], new byte[Core.CropSide * Core.CropSide * 4]);
        if (Core.xt5_crop(this, look.Film, look.Temp, look.Tint, look.Ev, (uint)x, (uint)y, rgba, err, (nuint)err.Length) != 0)
            throw new InvalidOperationException(Core.Text(err));
        return Core.Bitmap(rgba, Core.CropSide, Core.CropSide);
    }

    public void Export(Look look, string path)
    {
        var err = new byte[512];
        if (Core.xt5_export(this, look.Film, look.Temp, look.Tint, look.Ev, path, err, (nuint)err.Length) != 0)
            throw new InvalidOperationException(Core.Text(err));
    }
}
