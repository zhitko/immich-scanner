import { HttpErrorResponse, provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';

import { ArchiveApi, httpError } from './api';
import { Settings } from './models';

describe('ArchiveApi', () => {
  let api: ArchiveApi;
  let http: HttpTestingController;

  const settings: Settings = {
    immich_base_url: 'http://immich.local:2283',
    immich_api_key: 'key',
    output_format: 'jpeg',
    jpeg_quality: 95,
    default_album_id: '',
    default_visibility: '',
    device_name: '',
    resolution_dpi: 300,
    scan_format: 'tiff',
    scan_mode: 'Color',
    width_mm: null,
    height_mm: null,
    retouch_upscale: false,
    retouch_denoise: false,
    retouch_faces: false,
    retouch_colorize: false,
    retouch_scratches: false,
    retouch_color_balance: false,
    retouch_contrast: false,
    retouch_dust: false,
    retouch_deblur: false,
    retouch_gentle_denoise: false,
    retouch_paper_mesh: false,
    retouch_paper_embossed: false,
    retouch_light_corners: false,
    retouch_edge_fade: false,
    retouch_scanner_frame: false,
    retouch_output_scale: 4,
  };

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    api = TestBed.inject(ArchiveApi);
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => http.verify());

  it('lists scans that still need review', () => {
    api.listScans('open').subscribe((scans) => expect(scans).toEqual([]));
    const request = http.expectOne('/api/scans?state=open');
    expect(request.request.method).toBe('GET');
    request.flush([]);
  });

  it('lists scans across all upload states', () => {
    api.listScans('all').subscribe((scans) => expect(scans).toEqual([]));
    const request = http.expectOne('/api/scans?state=all');
    expect(request.request.method).toBe('GET');
    request.flush([]);
  });

  it('requests current processing defaults only when opening an editor', () => {
    api.getPhoto('photo-1', true).subscribe();
    http.expectOne('/api/photos/photo-1?apply_defaults=true').flush({});
    api.getScan('scan-1', true).subscribe();
    http.expectOne('/api/scans/scan-1?apply_defaults=true').flush({});

    api.getPhoto('photo-1').subscribe();
    http.expectOne('/api/photos/photo-1').flush({});
    api.getScan('scan-1').subscribe();
    http.expectOne('/api/scans/scan-1').flush({});
  });

  it('uploads one region and asks for detection', () => {
    api.upload('scan-1', ['region-1']).subscribe((body) => expect(body.job_id).toBe('job-1'));
    const upload = http.expectOne('/api/scans/scan-1/upload');
    expect(upload.request.body).toEqual({ region_ids: ['region-1'] });
    upload.flush({ job_id: 'job-1' });

    api.detect('scan-1').subscribe();
    const detect = http.expectOne('/api/scans/scan-1/detect');
    expect(detect.request.method).toBe('POST');
    detect.flush({ job_id: 'job-2' });
  });

  it('sends geometry and metadata to the region being edited', () => {
    api
      .patchRegion('scan-1', 'region-1', {
        center_x: 1,
        center_y: 2,
        width: 3,
        height: 4,
        angle_deg: 5,
      })
      .subscribe();
    const request = http.expectOne('/api/scans/scan-1/regions/region-1');
    expect(request.request.method).toBe('PATCH');
    expect(request.request.body).toEqual({
      center_x: 1,
      center_y: 2,
      width: 3,
      height: 4,
      angle_deg: 5,
    });
    request.flush({});
  });

  it('tests the Immich connection with the form values', () => {
    api.testConnection(settings).subscribe((result) => expect(result.version).toBe('3.3.5'));
    const request = http.expectOne('/api/settings/test');
    expect(request.request.body).toEqual(settings);
    request.flush({ ok: true, version: '3.3.5', album_count: 2 });
  });

  it('queues a retouch for one photo', () => {
    api
      .retouch('scan-1', 'region-1', {
        upscale: true,
        denoise: false,
        faces: false,
        colorize: false,
        scratches: false,
        color_balance: true,
        contrast: true,
        dust: true,
        deblur: true,
        gentle_denoise: true,
        paper_mesh: false,
        paper_embossed: false,
        light_corners: true,
        edge_fade: false,
        scanner_frame: true,
        output_scale: 2,
      })
      .subscribe((body) => expect(body.job_id).toBe('job-9'));
    const request = http.expectOne('/api/scans/scan-1/regions/region-1/retouch');
    expect(request.request.method).toBe('POST');
    expect(request.request.body).toEqual({
      upscale: true,
      denoise: false,
      faces: false,
      colorize: false,
      scratches: false,
      color_balance: true,
      contrast: true,
      dust: true,
      deblur: true,
      gentle_denoise: true,
      paper_mesh: false,
      paper_embossed: false,
      light_corners: true,
      edge_fade: false,
      scanner_frame: true,
      output_scale: 2,
    });
    request.flush({ job_id: 'job-9', region: {} });
  });

  it('downloads a model only after the license is accepted', () => {
    api
      .fetchRetouchModel('face-detection')
      .subscribe((model) => expect(model.id).toBe('face-detection'));
    const request = http.expectOne('/api/retouch/models/face-detection');
    expect(request.request.method).toBe('POST');
    expect(request.request.body).toEqual({ accept: true, force: false });
    request.flush({ id: 'face-detection' });
  });

  it('starts a bed scan', () => {
    api.startScan().subscribe((body) => expect(body.status).toBe('started'));
    const request = http.expectOne('/api/scanner/scan');
    expect(request.request.method).toBe('POST');
    request.flush({ status: 'started' });
  });

  it('reads a string detail from a failed response', () => {
    const error = new HttpErrorResponse({ status: 422, error: { detail: 'region is too small' } });
    expect(httpError(error)).toBe('region is too small');
    expect(httpError(new HttpErrorResponse({ status: 0, error: null }))).toBe(
      'The server is unreachable.',
    );
  });
});
