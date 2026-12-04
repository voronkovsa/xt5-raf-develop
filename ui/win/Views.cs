// The three drawn parts of the window: the zoomed picture, the navigator and the histogram.
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace XT5Develop;

/// The picture at `Model.Zoom` screen pixels per picture pixel: the enlarged preview, covered by full-size tiles as
/// they arrive. Drag to move.
sealed class Zoomed : FrameworkElement
{
    public Model? Model;
    Point? dragged;

    public Zoomed()
    {
        RenderOptions.SetBitmapScalingMode(this, BitmapScalingMode.HighQuality);
        Cursor = Cursors.SizeAll;
    }

    protected override void OnRender(DrawingContext dc)
    {
        dc.DrawRectangle(Brushes.Transparent, null, new Rect(RenderSize));      // the empty part takes the mouse too
        if (Model is not { Image: { } image, Zoom: { } zoom, Visible: { } v }) return;
        double k = zoom / Model.DisplayScale;       // WPF units per picture pixel
        // whole picture pixels, so that a tile pixel lands on whole screen pixels
        var (x0, y0, side) = (Math.Round(v.X), Math.Round(v.Y), (double)Core.CropSide);
        dc.DrawImage(image, new Rect(-x0 * k, -y0 * k, image.PixelWidth * 6 * k, image.PixelHeight * 6 * k));
        var tiles = new DrawingGroup();
        RenderOptions.SetBitmapScalingMode(tiles, BitmapScalingMode.NearestNeighbor);
        using (var t = tiles.Open())
        {
            foreach (var (tile, picture) in Model.Tiles)
            {
                var at = Model.Origin(tile);
                t.DrawImage(picture, new Rect((at.X - x0) * k, (at.Y - y0) * k, side * k, side * k));
            }
        }
        dc.DrawDrawing(tiles);
    }

    protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e)
    {
        dragged = e.GetPosition(this);
        CaptureMouse();
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        if (dragged is not { } from || !IsMouseCaptured) return;
        var to = e.GetPosition(this);
        Model?.Pan(to.X - from.X, to.Y - from.Y);
        dragged = to;
    }

    protected override void OnMouseLeftButtonUp(MouseButtonEventArgs e)
    {
        dragged = null;
        ReleaseMouseCapture();
    }
}

/// The whole picture, small, with the frame of what the zoomed main view shows; click or drag to go there.
sealed class Navigator : FrameworkElement
{
    public Model? Model;
    static readonly Pen Shadow = Frozen(new Pen(new SolidColorBrush(Color.FromArgb(160, 0, 0, 0)), 3));
    static readonly Pen Line = Frozen(new Pen(Brushes.White, 1));

    public Navigator() => RenderOptions.SetBitmapScalingMode(this, BitmapScalingMode.HighQuality);

    static Pen Frozen(Pen pen)
    {
        pen.Freeze();
        return pen;
    }

    /// Where the picture lies in this view.
    Rect Fitted(BitmapSource image)
    {
        double k = Math.Min(ActualWidth / image.PixelWidth, ActualHeight / image.PixelHeight);
        var (w, h) = (image.PixelWidth * k, image.PixelHeight * k);
        return new Rect((ActualWidth - w) / 2, (ActualHeight - h) / 2, w, h);
    }

    protected override void OnRender(DrawingContext dc)
    {
        dc.DrawRectangle(Brushes.Transparent, null, new Rect(RenderSize));
        if (Model is not { Image: { } image }) return;
        var fitted = Fitted(image);
        dc.DrawImage(image, fitted);
        var v = Model.VisiblePicture;
        if (v.IsEmpty) return;
        double k = fitted.Width / Model.Size.Width;
        var shown = new Rect(fitted.X + v.X * k, fitted.Y + v.Y * k, v.Width * k, v.Height * k);
        dc.DrawRectangle(null, Shadow, shown);
        dc.DrawRectangle(null, Line, shown);
    }

    void Go(MouseEventArgs e)
    {
        if (Model is not { Image: { } image }) return;
        var (at, fitted) = (e.GetPosition(this), Fitted(image));
        Model.Center = new Point(
            Math.Clamp((at.X - fitted.X) / fitted.Width, 0, 1) * Model.Size.Width,
            Math.Clamp((at.Y - fitted.Y) / fitted.Height, 0, 1) * Model.Size.Height);
    }

    protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e)
    {
        CaptureMouse();
        Go(e);
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        if (IsMouseCaptured) Go(e);
    }

    protected override void OnMouseLeftButtonUp(MouseButtonEventArgs e) => ReleaseMouseCapture();
}

/// Red, green and blue counts of the preview, overlaid. The tallest bar inside the range sets the scale, so a
/// spike of clipped pixels at either end does not flatten the rest.
sealed class Histogram : FrameworkElement
{
    uint[] bins = [];
    static readonly byte[] Back = [20, 20, 20];
    // blue, green, red parts of what each channel adds to the background
    static readonly byte[][] Add = [[44, 52, 191], [66, 157, 36], [191, 99, 8]];

    public uint[] Bins
    {
        set
        {
            if (ReferenceEquals(bins, value)) return;
            bins = value;
            InvalidateVisual();
        }
    }

    protected override void OnRender(DrawingContext dc)
    {
        dc.DrawRectangle(new SolidColorBrush(Color.FromRgb(Back[2], Back[1], Back[0])), null, new Rect(RenderSize));
        uint top = 0;
        for (int i = 0; i < bins.Length; i++)
            if (i % 256 != 0 && i % 256 != 255) top = Math.Max(top, bins[i]);
        var dpi = VisualTreeHelper.GetDpi(this);
        var (w, h) = ((int)Math.Round(ActualWidth * dpi.DpiScaleX), (int)Math.Round(ActualHeight * dpi.DpiScaleY));
        if (bins.Length != 768 || top == 0 || w < 2 || h < 1) return;
        // WPF cannot add colours while drawing, so the three areas are added up pixel by pixel
        var px = new byte[w * h * 4];
        for (int x = 0; x < w; x++)
        {
            double at = x * 255.0 / (w - 1);
            var (i, f) = ((int)at, at - (int)at);
            var tall = new double[3];
            for (int c = 0; c < 3; c++)
            {
                double count = bins[c * 256 + i] * (1 - f) + bins[c * 256 + Math.Min(i + 1, 255)] * f;
                tall[c] = Math.Min(count / top, 1) * h;
            }
            for (int y = 0; y < h; y++)
            {
                for (int p = 0; p < 3; p++)
                {
                    int v = Back[p];
                    for (int c = 0; c < 3; c++)
                        if (h - y - 0.5 < tall[c]) v += Add[c][p];
                    px[(y * w + x) * 4 + p] = (byte)Math.Min(v, 255);
                }
            }
        }
        dc.DrawImage(BitmapSource.Create(w, h, 96, 96, PixelFormats.Bgr32, null, px, w * 4), new Rect(RenderSize));
    }
}
