using System.ComponentModel;
using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace XT5Develop;

public partial class App : Application
{
    // numbers are written with a point, as the rest of the window is in English
    public App() => CultureInfo.DefaultThreadCurrentCulture = CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
}

/// A film in the gallery.
sealed class FilmItem(string name) : INotifyPropertyChanged
{
    BitmapSource? thumb;
    public event PropertyChangedEventHandler? PropertyChanged;
    public string Name => name;

    public BitmapSource? Thumb
    {
        get => thumb;
        set
        {
            if (ReferenceEquals(thumb, value)) return;
            thumb = value;
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(Thumb)));
        }
    }
}

public partial class MainWindow : Window
{
    static readonly double?[] ZoomSteps = [null, 1, 2, 4, 8];
    readonly Model model = new();
    readonly FilmItem[] films = [.. Core.Films.Select(name => new FilmItem(name))];
    /// Set while the controls are being brought in line with the model, so that they do not report it back as a change.
    bool showing;
    /// The file whose thumbnails the gallery shows.
    string? inGallery;
    int wheel;

    public MainWindow()
    {
        InitializeComponent();
        Zoomed.Model = Navigator.Model = model;
        Gallery.ItemsSource = films;
        model.Changed += Refresh;
        Refresh();
        DpiChanged += (_, e) => Scale(e.NewDpi.DpiScaleX);
        Loaded += (_, _) =>
        {
            Scale(VisualTreeHelper.GetDpi(this).DpiScaleX);
            // WPF reports the vertical wheel only: a sideways one (two fingers on a touchpad) comes as a window message
            HwndSource.FromHwnd(new WindowInteropHelper(this).Handle)?.AddHook(OnMessage);
            // a file given on the command line ("Open with"), or XT5_OPEN=<path>, is opened at launch
            if (Environment.GetCommandLineArgs().ElementAtOrDefault(1) is { } path) model.Open(path);
            else if (Environment.GetEnvironmentVariable("XT5_OPEN") is { Length: > 0 } env) model.Open(env);
        };
    }

    void Scale(double scale)
    {
        model.DisplayScale = scale;
        model.ViewPx = new Size(Picture.ActualWidth * scale, Picture.ActualHeight * scale);
    }

    /// Brings the window in line with the model.
    void Refresh()
    {
        showing = true;
        var look = model.Look;
        (Fit.Source, Histogram.Bins) = (model.Image, model.Histogram);
        Fit.Visibility = model.Zoom is null ? Visibility.Visible : Visibility.Collapsed;
        Zoomed.Visibility = model.Zoom is null ? Visibility.Collapsed : Visibility.Visible;
        Zoomed.InvalidateVisual();
        Navigator.InvalidateVisual();
        (Hint.Text, Hint.Visibility) = (model.Status, model.Image is null ? Visibility.Visible : Visibility.Collapsed);
        foreach (RadioButton step in ((Panel)ZoomFit.Parent).Children)
            step.IsChecked = double.Parse((string)step.Tag) == (model.Zoom ?? 0);
        (Ev.Value, Temp.Value, Tint.Value) = (look.Ev, look.Temp, look.Tint);
        (EvText.Text, TempText.Text, TintText.Text) = ($"{look.Ev:+0.00;-0.00} EV", $"{look.Temp:+0.00;-0.00}", $"{look.Tint:+0.00;-0.00}");
        bool asShot = look.Temp == 0 && look.Tint == 0;
        (WbText.Text, AsShot.IsEnabled) = (asShot ? "as shot" : "adjusted", !asShot);
        if (!ReferenceEquals(Info.ItemsSource, model.Info)) Info.ItemsSource = model.Info;
        Status.Text = model.Status;
        Progress.Visibility = model.Exporting ? Visibility.Visible : Visibility.Hidden;
        ExportButton.IsEnabled = model.Image is not null && !model.Exporting;
        for (int i = 0; i < films.Length; i++) films[i].Thumb = model.Thumbs[i];
        Gallery.SelectedIndex = (int)look.Film;
        showing = false;
        if (inGallery != model.Path && model.Thumbs[0] is not null)
        {
            // the thumbnails of a new file have another height: once they are laid out, show the chosen film again
            inGallery = model.Path;
            Dispatcher.BeginInvoke(() => Gallery.ScrollIntoView(Gallery.SelectedItem), System.Windows.Threading.DispatcherPriority.Loaded);
        }
    }

    void OnPictureSize(object sender, SizeChangedEventArgs e) => Scale(model.DisplayScale);

    void OnAdjust(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!showing) model.Look = model.Look with { Ev = (float)Ev.Value, Temp = (float)Temp.Value, Tint = (float)Tint.Value };
    }

    void OnReset(object sender, MouseButtonEventArgs e)
    {
        ((Slider)sender).Value = 0;
        e.Handled = true;       // or the second click moves the slider to where it landed
    }

    void OnAsShot(object sender, RoutedEventArgs e) => model.Look = model.Look with { Temp = 0, Tint = 0 };

    void OnFilm(object sender, SelectionChangedEventArgs e)
    {
        if (showing || Gallery.SelectedIndex < 0) return;
        model.Look = model.Look with { Film = (uint)Gallery.SelectedIndex };
        Gallery.ScrollIntoView(Gallery.SelectedItem);
    }

    void OnZoomStep(object sender, RoutedEventArgs e)
    {
        if (!showing && double.Parse((string)((RadioButton)sender).Tag) is var zoom) model.Zoom = zoom == 0 ? null : zoom;
    }

    /// The wheel moves the zoomed picture (sideways with Shift); with Ctrl, which is also how a touchpad reports a
    /// pinch, it goes through the zoom steps.
    void OnWheel(object sender, MouseWheelEventArgs e)
    {
        e.Handled = true;
        if (!Keyboard.Modifiers.HasFlag(ModifierKeys.Control))
        {
            double d = e.Delta * 0.5;
            if (Keyboard.Modifiers.HasFlag(ModifierKeys.Shift)) model.Pan(d, 0); else model.Pan(0, d);
            return;
        }
        wheel += e.Delta;       // a touchpad sends many small steps
        for (; Math.Abs(wheel) >= 120; wheel -= 120 * Math.Sign(wheel))
        {
            int step = Array.IndexOf(ZoomSteps, model.Zoom) + Math.Sign(wheel);
            if (model.Image is not null && step >= 0 && step < ZoomSteps.Length) model.Zoom = ZoomSteps[step];
        }
    }

    nint OnMessage(nint window, int message, nint wParam, nint lParam, ref bool handled)
    {
        const int WM_MOUSEHWHEEL = 0x020E;
        if (message == WM_MOUSEHWHEEL && Picture.IsMouseOver && model.Zoom is not null)
        {
            model.Pan(-(short)(wParam >> 16) * 0.5, 0);
            handled = true;
        }
        return 0;
    }

    protected override void OnPreviewKeyDown(KeyEventArgs e)
    {
        base.OnPreviewKeyDown(e);
        if (Keyboard.Modifiers != ModifierKeys.Control) return;
        if (e.Key == Key.O) OnOpen(this, e);
        else if (e.Key == Key.E && ExportButton.IsEnabled) OnExport(this, e);
        else return;
        e.Handled = true;
    }

    protected override void OnDragOver(DragEventArgs e)
    {
        e.Effects = e.Data.GetDataPresent(DataFormats.FileDrop) ? DragDropEffects.Copy : DragDropEffects.None;
        e.Handled = true;
    }

    protected override void OnDrop(DragEventArgs e)
    {
        if (e.Data.GetData(DataFormats.FileDrop) is string[] { Length: > 0 } files) model.Open(files[0]);
    }

    void OnOpen(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog { Filter = "Fujifilm RAF|*.raf" };
        if (dialog.ShowDialog(this) == true) model.Open(dialog.FileName);
    }

    void OnExport(object sender, RoutedEventArgs e)
    {
        if (model.Path is not { } raf) return;
        bool jpeg = Format.SelectedIndex == 0;
        var dialog = new SaveFileDialog
        {
            Filter = jpeg ? "JPEG|*.jpg;*.jpeg" : "PNG|*.png",
            DefaultExt = jpeg ? ".jpg" : ".png",
            AddExtension = true,
            InitialDirectory = System.IO.Path.GetDirectoryName(raf),
            FileName = $"{System.IO.Path.GetFileNameWithoutExtension(raf)}_{Core.Films[model.Look.Film]}{(jpeg ? ".jpg" : ".png")}",
        };
        if (dialog.ShowDialog(this) == true) model.Export(dialog.FileName);
    }
}
