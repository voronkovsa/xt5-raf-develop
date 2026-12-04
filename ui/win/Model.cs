// What the window shows and the work behind it; the same logic as `Model` in ui/mac. Lives on the UI thread, sends
// the picture work to the thread pool, and says `Changed` when the window has something to redraw.
using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Media.Imaging;

namespace XT5Develop;

/// A square of the full-size picture in the grid of `Core.CropSide`; the last row and column are moved inside the frame.
readonly record struct Tile(int I, int J);

sealed class Model
{
    public event Action? Changed;

    Look look = new((uint)Math.Max(Array.IndexOf(Core.Films, "provia"), 0));
    double? zoom;
    Point center;
    Size viewPx;
    Frame? frame;
    bool rendering, stale, tileBusy;

    public Look Look
    {
        get => look;
        set
        {
            if (value == look) return;
            look = value;
            Render();
            Tiles.Clear();
            FillTiles();
            Changed?.Invoke();
        }
    }

    /// The main view: null fits the whole picture (fast preview), a number is screen pixels per picture pixel, 1...8
    /// (full-size tiles through the full pipeline).
    public double? Zoom { get => zoom; set => Set(ref zoom, value); }
    /// The picture pixel in the middle of the zoomed main view.
    public Point Center { get => center; set => Set(ref center, value); }
    /// The main view in screen pixels.
    public Size ViewPx { get => viewPx; set => Set(ref viewPx, value); }
    /// Screen pixels per WPF unit.
    public double DisplayScale = 1;
    /// Size of the full-size picture.
    public Size Size { get; private set; }
    public BitmapSource? Image { get; private set; }
    public Dictionary<Tile, BitmapSource> Tiles { get; private set; } = [];
    public uint[] Histogram { get; private set; } = [];
    public KeyValuePair<string, string>[] Info { get; private set; } = [];
    public BitmapSource?[] Thumbs { get; private set; } = new BitmapSource?[Core.Films.Length];
    public string Status { get; private set; } = "Open a RAF or drop it here";
    public bool Exporting { get; private set; }
    public string? Path { get; private set; }

    void Set<T>(ref T field, T value)
    {
        if (EqualityComparer<T>.Default.Equals(field, value)) return;
        field = value;
        FillTiles();
        Changed?.Invoke();
    }

    public async void Open(string path)
    {
        string name = System.IO.Path.GetFileName(path);
        Status = $"Opening {name}…";
        Changed?.Invoke();
        Frame opened;
        try { opened = await Task.Run(() => Frame.Open(path)); }
        catch (Exception e)
        {
            Status = $"{name}: {e.Message}";
            Changed?.Invoke();
            return;
        }
        frame?.Dispose();
        (frame, Path, Status, Info, Size) = (opened, path, name, opened.Info, opened.Size);
        Tiles.Clear();
        center = new Point(Size.Width / 2, Size.Height / 2);
        var fresh = new Look(look.Film);        // a new file starts at its own as-shot white balance
        if (fresh == look)
        {
            Render();
            FillTiles();
            Changed?.Invoke();
        }
        else Look = fresh;
    }

    /// The part of the picture the zoomed main view shows, in picture pixels. Where the view is larger than the
    /// picture, the picture is centred and the rectangle reaches outside it.
    public Rect? Visible
    {
        get
        {
            if (zoom is not { } z || Size.Width <= 0 || viewPx.Width <= 0) return null;
            var (w, h) = (viewPx.Width / z, viewPx.Height / z);
            static double Start(double c, double v, double len) => v >= len ? (len - v) / 2 : Math.Clamp(c - v / 2, 0, len - v);
            return new Rect(Start(center.X, w, Size.Width), Start(center.Y, h, Size.Height), w, h);
        }
    }

    /// The part of the picture that the zoomed main view shows and that exists; empty if there is none.
    public Rect VisiblePicture => Visible is { } v ? Rect.Intersect(v, new Rect(Size)) : Rect.Empty;

    /// Moves the zoomed view by (dx, dy) WPF units, as if the picture were dragged.
    public void Pan(double dx, double dy)
    {
        if (zoom is not { } z || Visible is not { } v) return;
        // from the middle of what is shown, not from `center`, which may lie nearer to an edge than the view can go
        double Move(double mid, double d, double len) => Math.Clamp(mid - d * DisplayScale / z, 0, len);
        Center = new Point(Move(v.X + v.Width / 2, dx, Size.Width), Move(v.Y + v.Height / 2, dy, Size.Height));
    }

    public Point Origin(Tile tile) =>
        new(Math.Min(tile.I * Core.CropSide, Size.Width - Core.CropSide), Math.Min(tile.J * Core.CropSide, Size.Height - Core.CropSide));

    /// The tiles the zoomed view shows, nearest to its middle first.
    List<Tile> Wanted()
    {
        var v = VisiblePicture;
        if (v.IsEmpty || v.Width <= 0 || v.Height <= 0) return [];
        double side = Core.CropSide;
        var mid = new Point(v.X + v.Width / 2, v.Y + v.Height / 2);
        var cells = new List<Tile>();
        for (int j = (int)(v.Top / side); j <= (int)((v.Bottom - 1) / side); j++)
            for (int i = (int)(v.Left / side); i <= (int)((v.Right - 1) / side); i++)
                cells.Add(new Tile(i, j));
        return [.. cells.OrderBy(t => Math.Abs((t.I + 0.5) * side - mid.X) + Math.Abs((t.J + 0.5) * side - mid.Y))];
    }

    /// Develops the missing tiles of the zoomed view one at a time; each pass looks again at what is wanted, so
    /// a view that has moved on is not waited for. Until a tile arrives the enlarged preview shows in its place.
    async void FillTiles()
    {
        if (frame is null || tileBusy) return;
        tileBusy = true;
        while (true)
        {
            var (from, with, wanted) = (frame, look, Wanted());
            int missing = wanted.FindIndex(t => !Tiles.ContainsKey(t));
            if (missing < 0) break;
            var (tile, at) = (wanted[missing], Origin(wanted[missing]));
            try
            {
                var picture = await Task.Run(() => from.Crop(with, (int)at.X, (int)at.Y));
                if (with != look || from != frame) continue;
                if (Tiles.Count >= 48) Tiles = Tiles.Where(t => wanted.Contains(t.Key)).ToDictionary();    // 2.4 MB each
                Tiles[tile] = picture;
                Changed?.Invoke();
            }
            catch (Exception e)
            {
                if (from != frame) continue;    // another file was opened meanwhile
                Status = $"Full-size view: {e.Message}";
                Changed?.Invoke();
                break;                          // it would fail again
            }
        }
        tileBusy = false;
    }

    /// One render at a time; a change that arrives meanwhile is rendered right after, intermediate ones are skipped.
    async void Render()
    {
        if (frame is null) return;
        if (rendering)
        {
            stale = true;
            return;
        }
        rendering = true;
        do
        {
            stale = false;
            var (from, with) = (frame, look);
            try
            {
                var result = await Task.Run(() =>
                {
                    var (image, histogram) = from.Preview(with, 1, histogram: true);
                    var thumbs = Core.Films.Select((_, film) => (BitmapSource?)from.Preview(with with { Film = (uint)film }, 4).Image).ToArray();
                    return (image, histogram, thumbs);
                });
                if (from != frame) continue;
                (Image, Histogram, Thumbs) = result;
            }
            catch (Exception e)
            {
                if (from != frame) continue;
                Status = e.Message;
            }
            Changed?.Invoke();
        } while (stale);
        rendering = false;
    }

    public async void Export(string to)
    {
        if (frame is null) return;
        var (from, with, name) = (frame, look, System.IO.Path.GetFileName(to));
        (Exporting, Status) = (true, "Developing at full size…");
        Changed?.Invoke();
        var watch = Stopwatch.StartNew();
        try
        {
            await Task.Run(() => from.Export(with, to));
            Status = $"Saved {name} in {watch.Elapsed.TotalSeconds:0.0} s";
        }
        catch (Exception e) { Status = $"Not saved: {e.Message}"; }
        Exporting = false;
        Changed?.Invoke();
    }
}
