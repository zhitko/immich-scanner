import { Component, input, output } from '@angular/core';

import { EdgeStrength } from './models';

@Component({
  selector: 'app-edge-strength',
  template: `
    <label class="field">
      Edge fade correction
      <select [value]="value() ?? 100" [disabled]="disabled()" (change)="select($event)">
        <option value="50">Gentle (50%)</option>
        <option value="100">Standard (100%)</option>
        <option value="125">Strong (125%)</option>
      </select>
    </label>
    <small>Adjusts brightness and color only. Does not expand the repair area.</small>
  `,
})
export class EdgeStrengthControl {
  readonly value = input<EdgeStrength>();
  readonly disabled = input(false);
  readonly changed = output<EdgeStrength>();

  select(event: Event): void {
    const value = Number((event.target as HTMLSelectElement).value);
    if (value === 50 || value === 100 || value === 125) this.changed.emit(value);
  }
}
