use bitflags::bitflags;
use crossfont::{FontKey, GlyphKey, RasterizedGlyph};

use alacritty_terminal::term::cell::Flags;

use crate::display::SizeInfo;
use crate::display::content::RenderableCell;
use crate::gl;
use crate::gl::types::*;

mod atlas;
mod builtin_font;
mod gles2;
mod glsl3;
pub mod glyph_cache;

use atlas::Atlas;
pub use gles2::Gles2Renderer;
pub use glsl3::Glsl3Renderer;
pub use glyph_cache::GlyphCache;
use glyph_cache::{Glyph, LoadGlyph};

// NOTE: These flags must be in sync with their usage in the text.*.glsl shaders.
bitflags! {
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct RenderingGlyphFlags: u8 {
        const COLORED   = 0b0000_0001;
        const WIDE_CHAR = 0b0000_0010;
    }
}

/// Rendering passes, for both GLES2 and GLSL3 renderer.
#[repr(u8)]
enum RenderingPass {
    /// Rendering pass used to render background color in text shaders.
    Background = 0,

    /// The first pass to render text with both GLES2 and GLSL3 renderers.
    SubpixelPass1 = 1,

    /// The second pass to render text with GLES2 renderer.
    SubpixelPass2 = 2,

    /// The third pass to render text with GLES2 renderer.
    SubpixelPass3 = 3,
}

#[derive(Clone, Copy)]
struct RunStyle {
    line: usize,
    fg: crate::display::color::Rgb,
    bg: crate::display::color::Rgb,
    bg_alpha: f32,
    flags: Flags,
}

impl RunStyle {
    #[inline]
    fn from_cell(cell: &RenderableCell) -> Self {
        Self {
            line: cell.point.line,
            fg: cell.fg,
            bg: cell.bg,
            bg_alpha: cell.bg_alpha,
            flags: cell.flags,
        }
    }

    #[inline]
    fn matches(self, cell: &RenderableCell) -> bool {
        self.line == cell.point.line
            && self.fg == cell.fg
            && self.bg == cell.bg
            && (self.bg_alpha - cell.bg_alpha).abs() < f32::EPSILON
            && self.flags == cell.flags
    }
}

pub(in crate::renderer) struct TextRun {
    style: RunStyle,
    cells: Vec<RenderableCell>,
    text: String,
    last_column: usize,
    last_is_wide: bool,
}

impl TextRun {
    fn new(cell: RenderableCell) -> Self {
        let mut run = Self {
            style: RunStyle::from_cell(&cell),
            cells: Vec::new(),
            text: String::new(),
            last_column: 0,
            last_is_wide: false,
        };
        run.push(cell);
        run
    }

    #[inline]
    fn can_extend(&self, cell: &RenderableCell) -> bool {
        if !self.style.matches(cell) {
            return false;
        }

        let expected_column = self.last_column + usize::from(self.last_is_wide) + 1;
        cell.point.column.0 == expected_column
    }

    #[inline]
    fn shape_character(cell: &RenderableCell) -> char {
        if cell.flags.contains(Flags::HIDDEN) || cell.character == '\t' {
            ' '
        } else {
            cell.character
        }
    }

    #[inline]
    fn push(&mut self, cell: RenderableCell) {
        self.text.push(Self::shape_character(&cell));
        self.last_column = cell.point.column.0;
        self.last_is_wide = cell.flags.contains(Flags::WIDE_CHAR);
        self.cells.push(cell);
    }
}

fn split_text_runs<I: Iterator<Item = RenderableCell>>(cells: I) -> Vec<TextRun> {
    let mut runs = Vec::new();
    let mut current: Option<TextRun> = None;

    for cell in cells {
        if let Some(mut run) = current {
            if run.can_extend(&cell) {
                run.push(cell);
                current = Some(run);
            } else {
                runs.push(run);
                current = Some(TextRun::new(cell));
            }
        } else {
            current = Some(TextRun::new(cell));
        }
    }

    if let Some(run) = current {
        runs.push(run);
    }

    runs
}

pub trait TextRenderer<'a> {
    type Shader: TextShader;
    type RenderBatch: TextRenderBatch;
    type RenderApi: TextRenderApi<Self::RenderBatch>;

    /// Get loader API for the renderer.
    fn loader_api(&mut self) -> LoaderApi<'_>;

    /// Draw cells.
    fn draw_cells<'b: 'a, I: Iterator<Item = RenderableCell>>(
        &'b mut self,
        size_info: &'b SizeInfo,
        glyph_cache: &'a mut GlyphCache,
        cells: I,
    ) {
        if !glyph_cache.ligatures_enabled() {
            self.with_api(size_info, |mut api| {
                for cell in cells {
                    api.draw_cell(cell, glyph_cache, size_info);
                }
            });
            return;
        }

        let text_runs = split_text_runs(cells);
        self.with_api(size_info, |mut api| {
            for text_run in text_runs {
                api.draw_text_run(text_run, glyph_cache, size_info);
            }
        })
    }

    fn with_api<'b: 'a, F, T>(&'b mut self, size_info: &'b SizeInfo, func: F) -> T
    where
        F: FnOnce(Self::RenderApi) -> T;

    fn program(&self) -> &Self::Shader;

    /// Resize the text rendering.
    fn resize(&self, size: &SizeInfo) {
        unsafe {
            let program = self.program();
            gl::UseProgram(program.id());
            update_projection(program.projection_uniform(), size);
            gl::UseProgram(0);
        }
    }

    /// Invoke renderer with the loader.
    fn with_loader<F: FnOnce(LoaderApi<'_>) -> T, T>(&mut self, func: F) -> T {
        unsafe {
            gl::ActiveTexture(gl::TEXTURE0);
        }

        func(self.loader_api())
    }
}

pub trait TextRenderBatch {
    /// Check if `Batch` is empty.
    fn is_empty(&self) -> bool;

    /// Check whether the `Batch` is full.
    fn full(&self) -> bool;

    /// Get texture `Batch` is using.
    fn tex(&self) -> GLuint;

    /// Add item to the batch.
    fn add_item(&mut self, cell: &RenderableCell, glyph: &Glyph, size_info: &SizeInfo);
}

pub trait TextRenderApi<T: TextRenderBatch>: LoadGlyph {
    /// Get `Batch` the api is using.
    fn batch(&mut self) -> &mut T;

    /// Render the underlying data.
    fn render_batch(&mut self);

    /// Add item to the rendering queue.
    #[inline]
    fn add_render_item(&mut self, cell: &RenderableCell, glyph: &Glyph, size_info: &SizeInfo) {
        // Flush batch if tex changing.
        if !self.batch().is_empty() && self.batch().tex() != glyph.tex_id {
            self.render_batch();
        }

        self.batch().add_item(cell, glyph, size_info);

        // Render batch and clear if it's full.
        if self.batch().full() {
            self.render_batch();
        }
    }

    fn determine_font_key(flags: Flags, glyph_cache: &GlyphCache) -> FontKey {
        match flags & Flags::BOLD_ITALIC {
            Flags::BOLD_ITALIC => glyph_cache.bold_italic_key,
            Flags::ITALIC => glyph_cache.italic_key,
            Flags::BOLD => glyph_cache.bold_key,
            _ => glyph_cache.font_key,
        }
    }

    fn render_zero_widths<I>(
        &mut self,
        zero_width_chars: I,
        cell: &RenderableCell,
        font_key: FontKey,
        glyph_cache: &mut GlyphCache,
        size_info: &SizeInfo,
    ) where
        I: Iterator<Item = char>,
    {
        for character in zero_width_chars {
            let glyph_key = GlyphKey { font_key, size: glyph_cache.font_size, character };
            let glyph = glyph_cache.get(glyph_key, self, false);
            self.add_render_item(cell, &glyph, size_info);
        }
    }

    fn draw_text_run(&mut self, text_run: TextRun, glyph_cache: &mut GlyphCache, size_info: &SizeInfo) {
        let hidden = text_run.style.flags.contains(Flags::HIDDEN);
        let font_key = Self::determine_font_key(text_run.style.flags, glyph_cache);

        let Some(shaped_glyphs) = (!hidden)
            .then(|| glyph_cache.shape_run(&text_run.text, font_key, self))
            .flatten()
        else {
            for cell in text_run.cells {
                self.draw_cell(cell, glyph_cache, size_info);
            }
            return;
        };

        for (index, cell) in text_run.cells.into_iter().enumerate() {
            let glyph = shaped_glyphs.get(index).copied().unwrap_or_default();
            self.add_render_item(&cell, &glyph, size_info);

            let zero_width_chars = cell
                .extra
                .as_ref()
                .and_then(|extra| extra.zerowidth.as_ref())
                .map(|chars| chars.iter().copied().filter(|character| *character != ' '))
                .into_iter()
                .flatten();
            self.render_zero_widths(zero_width_chars, &cell, font_key, glyph_cache, size_info);
        }
    }

    /// Draw cell.
    fn draw_cell(
        &mut self,
        mut cell: RenderableCell,
        glyph_cache: &mut GlyphCache,
        size_info: &SizeInfo,
    ) {
        let font_key = Self::determine_font_key(cell.flags, glyph_cache);

        let hidden = cell.flags.contains(Flags::HIDDEN);
        if cell.character == '\t' || hidden {
            cell.character = ' ';
        }

        let glyph_key = GlyphKey { font_key, size: glyph_cache.font_size, character: cell.character };
        let glyph = glyph_cache.get(glyph_key, self, true);
        self.add_render_item(&cell, &glyph, size_info);

        let zero_width_chars = cell
            .extra
            .as_ref()
            .and_then(|extra| extra.zerowidth.as_ref())
            .filter(|_| !hidden)
            .map(|chars| chars.iter().copied())
            .into_iter()
            .flatten();
        self.render_zero_widths(zero_width_chars, &cell, font_key, glyph_cache, size_info);
    }
}

pub trait TextShader {
    fn id(&self) -> GLuint;

    /// Id of the projection uniform.
    fn projection_uniform(&self) -> GLint;
}

#[derive(Debug)]
pub struct LoaderApi<'a> {
    active_tex: &'a mut GLuint,
    atlas: &'a mut Vec<Atlas>,
    current_atlas: &'a mut usize,
}

impl LoadGlyph for LoaderApi<'_> {
    fn load_glyph(&mut self, rasterized: &RasterizedGlyph) -> Glyph {
        Atlas::load_glyph(self.active_tex, self.atlas, self.current_atlas, rasterized)
    }

    fn clear(&mut self) {
        Atlas::clear_atlas(self.atlas, self.current_atlas)
    }
}

fn update_projection(u_projection: GLint, size: &SizeInfo) {
    let width = size.width();
    let height = size.height();
    let padding_x = size.padding_x();
    let padding_y = size.padding_y();

    // Bounds check.
    if (width as u32) < (2 * padding_x as u32) || (height as u32) < (2 * padding_y as u32) {
        return;
    }

    // Compute scale and offset factors, from pixel to ndc space. Y is inverted.
    //   [0, width - 2 * padding_x] to [-1, 1]
    //   [height - 2 * padding_y, 0] to [-1, 1]
    let scale_x = 2. / (width - 2. * padding_x);
    let scale_y = -2. / (height - 2. * padding_y);
    let offset_x = -1.;
    let offset_y = 1.;

    unsafe {
        gl::Uniform4f(u_projection, offset_x, offset_y, scale_x, scale_y);
    }
}
